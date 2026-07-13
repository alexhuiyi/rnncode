import re
import os
import json
import numpy as np
from config import Config

PAD = 0
UNK = 1
SOS = 2  # Start of Poem
EOS = 3  # End of Poem


def _parse_raw_data(author=None, constrain=None, src='./data/tang/', category="poet.tang"):
    """
    解析原始唐诗 JSON 文件，繁→简，保存为 peot.txt
    （和参考代码一致，首次运行需要）
    """
    def sentence_parse(para):
        result = re.subn(r"（.*）", "", para)[0]
        result = re.subn(r"{.*}", "", result)[0]
        result = re.subn(r"《.*》", "", result)[0]
        result = re.subn(r"[\]\[]", "", result)[0]
        r = "".join(s for s in result if s not in set('0123456789-'))
        r = re.subn(r"。。", "。", r)[0]
        return r

    def handle_json(file):
        rst = []
        data = json.loads(open(file, encoding='utf-8').read())
        for poetry in data:
            if author is not None and poetry.get("author") != author:
                continue
            pdata = ""
            p = poetry.get("paragraphs")
            flag = False
            for s in p:
                sp = re.split(r"[，！。]", s)
                for tr in sp:
                    if constrain is not None and len(tr) != constrain and len(tr) != 0:
                        flag = True
                        break
                if flag:
                    break
            if flag:
                continue
            for sentence in poetry.get("paragraphs"):
                pdata += sentence
            pdata = sentence_parse(pdata)
            if pdata != "":
                rst.append(pdata)
        return rst

    data = []
    import opencc
    cc = opencc.OpenCC('t2s')
    for filename in os.listdir(src):
        if filename.startswith(category):
            poems = handle_json(os.path.join(src, filename))
            for poem in poems:
                poem = cc.convert(poem)
                data.append(poem)
    with open('./data/peot.txt', 'w', encoding='utf-8') as f:
        f.write("\n".join(data))
    return data


def pad_sequences(sequences, maxlen=None, padding='post', truncating='post', value=0.):
    """和参考代码一致的 pad 函数"""
    lengths = [len(x) for x in sequences]
    if maxlen is None:
        maxlen = np.max(lengths)
    num_samples = len(sequences)
    x = np.full((num_samples, maxlen), value, dtype='int32')
    for idx, s in enumerate(sequences):
        if len(s) == 0:
            continue
        if truncating == 'post':
            trunc = s[:maxlen]
        else:
            trunc = s[-maxlen:]
        if padding == 'post':
            x[idx, :len(trunc)] = trunc
        else:
            x[idx, -len(trunc):] = trunc
    return x


def get_data(config):
    """加载诗歌数据，构建词表，padding，返回 (data, word2idx, idx2word)"""
    # 尝试加载缓存
    if os.path.exists(config.pickle_path):
        data = np.load(config.pickle_path, allow_pickle=True)
        return data['data'], data['word2idx'].item(), data['idx2word'].item()

    # 从 peot.txt 构建
    with open(config.data_path, 'r', encoding='utf-8') as f:
        lines = f.read().split('\n')

    # 构建词表（和参考代码一样，偏移 4 给特殊 token）
    chars = {ch for line in lines for ch in line}
    word2idx = {ch: i + 4 for i, ch in enumerate(sorted(chars))}
    word2idx['PAD'] = PAD
    word2idx['UNK'] = UNK
    word2idx['SOS'] = SOS
    word2idx['EOS'] = EOS
    idx2word = {v: k for k, v in word2idx.items()}

    # 加 SOS/EOS 标记，转索引
    new_data = []
    for line in lines:
        tokens = [SOS] + [word2idx.get(ch, UNK) for ch in line] + [EOS]
        new_data.append(tokens)

    # padding/截断到定长
    pad_data = pad_sequences(new_data, maxlen=config.max_len, padding='post', truncating='post', value=PAD)

    # 保存缓存
    os.makedirs(os.path.dirname(config.pickle_path), exist_ok=True)
    np.savez_compressed(config.pickle_path, data=pad_data, word2idx=word2idx, idx2word=idx2word)
    print(f"[data] 缓存保存至 {config.pickle_path}")

    return pad_data, word2idx, idx2word


if __name__ == '__main__':
    # 首次运行：从 JSON 解析原始数据
    # data = _parse_raw_data()
    cfg = Config()
    d, w2i, i2w = get_data(cfg)
    print(f"数据条数: {len(d)}")
    print(f"词表大小: {len(w2i)}")
