"""
快速生成脚本：用训练好的 checkpoint 直接生成古诗
用法：
  python generate.py                                    # 默认种子
  python generate.py --seed "春风又绿江南岸"             # 续写指定内容
  python generate.py --seed "人工智能" --mode acrostic   # 藏头诗
  python generate.py --seed "月" --temp 0.8 --topk 10   # 调参
"""

import argparse
import torch
import random
import numpy as np

from config import Config
from process import get_data
from model import Seq2Seq


def main():
    parser = argparse.ArgumentParser(description='古诗生成')
    parser.add_argument('--seed', type=str, default='丽日照残春', help='起始字/续写种子')
    parser.add_argument('--mode', type=str, default='normal', choices=['normal', 'acrostic'])
    parser.add_argument('--temp', type=float, default=0.8, help='采样温度')
    parser.add_argument('--topk', type=int, default=0, help='Top-K 采样')
    parser.add_argument('--rep-penalty', type=float, default=1.2, help='重复惩罚 [1.0=关]')
    parser.add_argument('--num', type=int, default=1, help='生成几首')
    args = parser.parse_args()

    # 加载配置
    config = Config()
    config.do_train = False
    config.do_test = False
    config.do_predict = True
    config.do_load_model = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.device = device

    # 加载数据 + 词表
    data, word2idx, idx2word = get_data(config)
    config.word2idx = word2idx
    config.idx2word = idx2word

    # 加载模型
    model = Seq2Seq(len(word2idx), config.embedding_dim, config.hidden_dim,
                    config.num_layers, config.dropout)
    model.load_state_dict(torch.load(config.load_path, map_location=device))
    model.to(device)
    model.eval()

    from main import Trainer
    trainer = Trainer(model, config)
    trainer.temperature = args.temp
    trainer.topk = args.topk
    trainer.repetition_penalty = args.rep_penalty

    print(f'=== 种子: "{args.seed}" | 模式: {args.mode} | 温度: {args.temp} | Top-K: {args.topk} | 重复惩罚: {args.rep_penalty} ===\n')
    for i in range(args.num):
        if args.mode == 'acrostic':
            result = trainer.gen_acrostic(args.seed)
        else:
            result = trainer.generate(args.seed)
        print(f'[{i+1}] {"".join(result)}\n')


if __name__ == '__main__':
    main()
