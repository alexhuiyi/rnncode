import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class Encoder(nn.Module):
    """编码器：通过 PackedSequence 处理变长输入，输出最后有效 token 的 hidden state"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths=None):
        """
        Args:
            x: (batch, seq_len) — 已按 length 降序排列
            lengths: (batch,) — 每条序列的实际长度（不含 PAD）
        Returns:
            hidden, cell: (num_layers, batch, hidden_dim)
                          hidden/cell 来自每条序列的最后一个有效 token（不是 PAD）
        """
        embedded = self.dropout(self.embedding(x))
        if lengths is not None and lengths.max() > lengths.min():
            # PackedSequence 跳过 PAD tokens，让 LSTM 只看真实 token
            # lengths 必须是降序 + 在 CPU
            packed = pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=True
            )
            _, (hidden, cell) = self.rnn(packed)
        else:
            # 等长时退化到普通处理（也兼容无 lengths 的调用）
            _, (hidden, cell) = self.rnn(embedded)
        return hidden, cell


class Decoder(nn.Module):
    """解码器：从编码器状态开始，逐字生成"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, cell):
        """Teacher forcing 模式：一次输入完整目标序列"""
        embedded = self.dropout(self.embedding(x))
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output)
        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    """
    Encoder-Decoder Seq2Seq 古诗生成模型（方案2）

    训练:
      Encoder 通过 PackedSequence 处理 [SOP, w1,...,wn, EOP]，
      输出最后有效 token（EOP）的 hidden/cell state。
      Decoder 从该状态初始化，teacher forcing 逐字预测目标序列。

    生成:
      编码 prefix/seed 作为上下文 → 初始化 Decoder → 逐字生成。
      无上下文时零初始化回退到 LM 模式（训练中 10% 样本用零初始化保证兼容）。
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder = Encoder(vocab_size, embedding_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(vocab_size, embedding_dim, hidden_dim, num_layers, dropout)

    def forward(self, src, trg=None, src_lengths=None, zero_init=False):
        """
        Args:
            src:          (batch, src_len) — Encoder 输入（已按 length 降序排列）
            trg:          (batch, trg_len) — Decoder 目标序列
            src_lengths:  (batch,)         — src 每条的实际长度
            zero_init:    bool             — True 则 decoder 零初始化（LM 模式）
        Returns:
            outputs: (batch, trg_len, vocab_size)
        """
        if zero_init:
            # Decoder LM 模式：零初始化（训练中混入 10% 保证生成兼容）
            batch_size = src.size(0)
            device = src.device
            enc_hidden = torch.zeros(self.decoder.rnn.num_layers, batch_size,
                                      self.decoder.rnn.hidden_size, device=device)
            enc_cell = torch.zeros_like(enc_hidden)
        else:
            # Encoder 通过 packing 输出最后有效 token 的状态
            enc_hidden, enc_cell = self.encoder(src, src_lengths)

        if trg is None:
            return None, None

        # Decoder teacher forcing: input = [SOS, w1, ..., w_{n-1}]
        batch_size, trg_len = trg.size()
        device = src.device
        sos = torch.full((batch_size, 1), 2, dtype=torch.long, device=device)
        decoder_input = torch.cat([sos, trg[:, :-1]], dim=1)

        outputs, _, _ = self.decoder(decoder_input, enc_hidden, enc_cell)
        return outputs, None

    def encode(self, x):
        """编码输入序列，返回 hidden/cell 供 Decoder 初始化"""
        hidden, cell = self.encoder(x)
        return hidden, cell

    def decode_lm(self, input_char):
        """LM 模式单步解码（零初始化）"""
        batch_size = input_char.size(0) if input_char.dim() > 1 else 1
        device = input_char.device
        hidden = torch.zeros(self.decoder.rnn.num_layers, batch_size,
                              self.decoder.rnn.hidden_size, device=device)
        cell = torch.zeros_like(hidden)
        return self.decode_step(input_char, hidden, cell)

    def decode_step(self, input_char, hidden, cell):
        """单步解码"""
        if input_char.dim() == 1:
            input_char = input_char.unsqueeze(1)
        output, hidden, cell = self.decoder(input_char, hidden, cell)
        return output.squeeze(1), hidden, cell
