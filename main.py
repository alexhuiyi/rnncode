import random
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config
from process import get_data
from model import Seq2Seq
from utils import set_seed, set_logger

logger = logging.getLogger(__name__)

PAD_IDX = 0
UNK_IDX = 1
SOP_IDX = 2   # Start of Poem
EOP_IDX = 3   # End of Poem


def split_train_test(data, train_ratio=0.8, shuffle=True):
    if shuffle:
        random.shuffle(data)
    total = len(data)
    train_total = int(total * train_ratio)
    train_data = data[:train_total]
    test_data = data[train_total:]
    print(f'总共有数据 {total} 条')
    print(f'训练集 {train_total} 条，测试集 {total - train_total} 条')
    return train_data, test_data


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
        self.temperature = 0.8
        self.topk = 10
        self.repetition_penalty = 1.0  # 1.0=关, >1.0 重复惩罚

    def train(self, train_loader, test_loader=None):
        optimizer = optim.Adam(self.model.parameters(),
                               lr=self.config.lr,
                               weight_decay=self.config.weight_decay)
        global_step = 0
        best_test_loss = float("inf")
        best_epoch = None
        total_step = len(train_loader) * self.config.num_epoch

        for epoch in range(1, self.config.num_epoch + 1):
            self.model.train()
            total_loss = 0.

            for train_step, train_data in enumerate(train_loader):
                train_data = train_data.long().to(self.config.device)

                # src = [SOP, w1, ..., wn, EOP, PAD...]  (去掉最后一个PAD)
                # trg = [w1, ..., wn, EOP, PAD...]
                src = train_data[:, :-1]
                trg = train_data[:, 1:]

                # ── 计算实际长度（不含 PAD），按长度降序排列 ──
                src_lengths = (src != 0).sum(dim=1).clamp(min=1)
                sort_idx = src_lengths.argsort(descending=True)
                src = src[sort_idx]
                trg = trg[sort_idx]
                src_lengths = src_lengths[sort_idx]

                # ── 混合初始化：90% encoder-init, 10% zero-init ──
                zero_init = random.random() < 0.1

                outputs, _ = self.model(src, trg, src_lengths, zero_init=zero_init)

                loss = self.criterion(
                    outputs.reshape(-1, outputs.size(-1)),
                    trg.reshape(-1)
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()

                total_loss += loss.item()
                logger.info(f'epoch:{epoch} step:{global_step}/{total_step} loss:{loss.item():.4f}')
                global_step += 1

            avg_loss = total_loss / len(train_loader)
            logger.info(f'epoch:{epoch} avg_loss:{avg_loss:.4f}')

            if self.config.do_test and test_loader is not None:
                test_loss = self.test(test_loader)
                if test_loss < best_test_loss:
                    torch.save(self.model.state_dict(), self.config.save_path)
                    best_test_loss = test_loss
                    best_epoch = epoch
                logger.info(f'epoch:{epoch} test_loss:{test_loss:.4f}')

        logger.info(f'===== 训练完成 =====')
        if best_epoch is not None:
            logger.info(f'最佳 epoch: {best_epoch}, test_loss: {best_test_loss:.4f}')

    @torch.no_grad()
    def test(self, test_loader):
        self.model.eval()
        total_loss = 0.
        for test_data in test_loader:
            test_data = test_data.long().to(self.config.device)
            src = test_data[:, :-1]
            trg = test_data[:, 1:]

            src_lengths = (src != 0).sum(dim=1).clamp(min=1)
            sort_idx = src_lengths.argsort(descending=True)
            src = src[sort_idx]
            trg = trg[sort_idx]
            src_lengths = src_lengths[sort_idx]

            outputs, _ = self.model(src, trg, src_lengths)
            loss = self.criterion(
                outputs.reshape(-1, outputs.size(-1)),
                trg.reshape(-1)
            )
            total_loss += loss.item()
        return total_loss / len(test_loader)

    @torch.no_grad()
    def _sample(self, logits, penalty_ids=None):
        """温度采样 + 可选 Top-K + 重复惩罚"""
        logits = logits / self.temperature
        if self.repetition_penalty > 1.0 and penalty_ids is not None:
            for tid in set(penalty_ids):
                logits[tid] /= self.repetition_penalty
        if self.topk > 0:
            values, _ = torch.topk(logits, self.topk)
            logits[logits < values[-1]] = float('-inf')
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1).item()

    @torch.no_grad()
    def _lm_step(self, input_char, hidden, cell):
        """
        单步解码。
        hidden=None → 零初始化（LM 模式）
        hidden!=None → 续用之前的状态
        """
        if hidden is None:
            return self.model.decode_lm(input_char)
        return self.model.decode_step(input_char, hidden, cell)

    @torch.no_grad()
    def generate(self, start_words, prefix_words=None):
        """
        生成续写。

        如果 prefix_words 提供 → 编码为 Decoder 上下文 → 逐字生成。
        否则 → 零初始化 Decoder。
        """
        config = self.config
        results = list(start_words)

        # ── 编码上下文 ──
        hidden, cell = None, None
        if prefix_words:
            ctx = [SOP_IDX] + [config.word2idx.get(w, UNK_IDX) for w in prefix_words]
            x = torch.tensor([ctx], dtype=torch.long, device=config.device)
            hidden, cell = self.model.encode(x)

        input_char = torch.full((1,), SOP_IDX, dtype=torch.long, device=config.device)

        for i in range(config.max_gen_len):
            out, hidden, cell = self._lm_step(input_char, hidden, cell)

            if i < len(start_words):
                w = results[i]
                input_char = torch.tensor([config.word2idx.get(w, UNK_IDX)],
                                          dtype=torch.long, device=config.device)
            else:
                top_idx = self._sample(out[0])
                w = config.idx2word.get(top_idx, 'UNK')
                if w == 'EOP':
                    break
                results.append(w)
                input_char = torch.tensor([top_idx], dtype=torch.long, device=config.device)

        return results

    @torch.no_grad()
    def gen_acrostic(self, start_words, prefix_words=None):
        """
        藏头诗：每句开头强制用藏头字。
        """
        config = self.config
        results = []
        start_word_len = len(start_words)

        # ── 编码上下文 ──
        hidden, cell = None, None
        if prefix_words:
            ctx = [SOP_IDX] + [config.word2idx.get(w, UNK_IDX) for w in prefix_words]
            x = torch.tensor([ctx], dtype=torch.long, device=config.device)
            hidden, cell = self.model.encode(x)

        input_char = torch.full((1,), SOP_IDX, dtype=torch.long, device=config.device)
        pre_word = 'SOP'
        index = 0

        for _ in range(config.max_gen_len):
            out, hidden, cell = self._lm_step(input_char, hidden, cell)
            top_idx = self._sample(out[0])
            w = config.idx2word.get(top_idx, 'UNK')

            if pre_word in ('。', '！', 'SOP'):
                if index == start_word_len:
                    break
                w = start_words[index]
                index += 1
                input_char = torch.tensor([config.word2idx.get(w, UNK_IDX)],
                                          dtype=torch.long, device=config.device)
            else:
                if w == 'EOP':
                    break
                input_char = torch.tensor([top_idx], dtype=torch.long, device=config.device)

            results.append(w)
            pre_word = w

        return results


if __name__ == '__main__':
    config = Config()
    set_seed(123)
    set_logger('./main.log')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.device = device
    print(f'使用设备: {device}')

    data, word2idx, idx2word = get_data(config)
    config.word2idx = word2idx
    config.idx2word = idx2word
    vocab_size = len(word2idx)
    print(f'词表大小: {vocab_size}')

    train_data, test_data = split_train_test(data)

    train_loader = DataLoader(torch.from_numpy(train_data).long(),
                              batch_size=config.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(torch.from_numpy(test_data).long(),
                             batch_size=config.batch_size, shuffle=False, num_workers=0)

    model = Seq2Seq(vocab_size, config.embedding_dim, config.hidden_dim,
                    config.num_layers, config.dropout)

    if config.do_load_model:
        print('加载已有模型...')
        model.load_state_dict(torch.load(config.load_path, map_location=device))

    model.to(device)

    trainer = Trainer(model, config)
    if config.do_train:
        trainer.train(train_loader, test_loader if config.do_test else None)

    if config.do_predict:
        result = trainer.generate('丽日照残春')
        print(''.join(result))
        print('---')
        result = trainer.gen_acrostic('深度学习')
        print(''.join(result))
