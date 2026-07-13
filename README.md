# Seq2Seq 古诗生成

基于 PyTorch 的 Encoder-Decoder Seq2Seq 古诗（唐诗）生成模型。

## 项目结构

```
rnncode/
├── README.md          # 本文件
├── config.py          # 配置类（数据路径、模型参数、训练开关）
├── process.py         # 数据加载、词表构建、Padding
├── model.py           # Encoder + Decoder + Seq2Seq 模型
├── main.py            # Trainer：训练/测试/生成/藏头诗
├── generate.py        # 独立生成脚本（命令行参数）
├── utils.py           # set_seed + set_logger
├── run.sbatch         # HPC 训练作业脚本
├── data/              # 数据目录
│   ├── peot.txt       # 原始唐诗文本
│   ├── tang/          # JSON 原始数据
│   └── tang.npz       # 预处理缓存
└── checkpoints/
    └── seq2seq.pt     # 训练好的模型权重
```

## 快速开始：生成古诗

### 续写

```bash
# 默认种子
python generate.py

# 指定起始字
python generate.py --seed "春风又绿江南岸"

# 单字种子
python generate.py --seed "月"

# 生多首
python generate.py --seed "日暮苍山远" --num 3
```

### 藏头诗

```bash
python generate.py --seed "人工智能" --mode acrostic
python generate.py --seed "深度学习" --mode acrostic
python generate.py --seed "明月清风" --mode acrostic
```

### 调参

```bash
# 降低温度→更保守（推荐 0.6-1.0）
python generate.py --seed "月" --temp 0.6

# Top-K 控制多样性（5-20）
python generate.py --seed "月" --topk 5

# 重复惩罚（1.0=关，1.2=轻度惩罚）
python generate.py --seed "月" --rep-penalty 1.0
```

## 训练

### 本地训练

修改 `config.py`：

```python
self.do_train = True
self.do_test = True
self.do_load_model = True   # 从已有 checkpoint 继续训练
self.num_epoch = 20
```

然后运行：

```bash
python main.py
```

### HPC（武大超算）训练

```bash
# 同步代码
rsync -avz * whu-hpc:~/project/rnncode/

# 提交
ssh whu-hpc "cd ~/project/rnncode && sbatch run.sbatch"

# 查看状态
ssh whu-hpc "squeue -u clli_26"
```

### 训练细节

| 参数 | 值 |
|------|------|
| 数据 | 57598 首唐诗 |
| 词表 | 8840 字 |
| Embedding | 300 维 |
| Hidden | 256 维 × 2 层 |
| Batch size | 128 |
| Learning rate | 1e-3 |
| 最大长度 | 125 字 |
| 设备 | Tesla V100 (16GB) |
| 单 epoch | 约 21 秒 |

**训练策略**: Decoder 以 Language Model 模式训练（零初始化隐状态），Encoder 作为辅助。这样推理时 Decoder 可以独立生成，不受 Encoder 状态退化影响。

## 模型架构

```
Encoder (2-layer LSTM, 300→256)
  └── 零初始化（训练时仅用于辅助，生成时不使用）
  
Decoder (2-layer LSTM, 300→256) + Linear(256→8840)
  └── Language Model 模式
      └── 训练：零初始化隐状态 + Teacher Forcing
      └── 生成：零初始化隐状态 + 自回归 + Temperature/Top-K 采样
```

- **Encoder**: `nn.Embedding(8840, 300)` + `nn.LSTM(300, 256, num_layers=2)`
- **Decoder**: `nn.Embedding(8840, 300)` + `nn.LSTM(300, 256, num_layers=2)` + `nn.Linear(256, 8840)`
- **总参数量**: ~8M
- **无 Attention**、无 Beam Search、无 YAML 配置

## 生成控制参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--temp` | 0.8 | 采样温度。越低越保守（0.6），越高越随机（1.2） |
| `--topk` | 10 | 每次只从概率最高的 K 个字中采样。0=关闭 |
| `--rep-penalty` | 1.2 | 重复惩罚。1.0=关，>1.0 压低已出现过的字 |

## 生成示例

### 续写

| 种子 | 生成 |
|------|------|
| 丽日照残春 | 丽日照残春，春光映绮罗。玉楼初夕转，玉帐动长空。晓日风光落，长城草已生。长条不知日，长有玉楼春。 |
| 月 | 月照天地出，星门出地平。云峰飞去路，天月出连山。海水烟沙去，云云海水来。何时望高处，何处见江边。 |
| 日暮苍山远 | 日暮苍山远，悠悠云雨深。何为不得道，不见有年人。 |

### 藏头诗

| 种子 | 生成 |
|------|------|
| 深度学习 | 深山高阁下，山上有仙人。度处山花落，遥知月气明。学言方是世，无意是无人。习说无人处，何人见一杯。 |
| 明月清风 | 明月照长安，白发如何处。月色如有心，明月无如此。清风吹玉管，万里愁风起。风流一夜风，不觉秋光满。 |

## 依赖

- Python 3.8+
- PyTorch 2.0+（CUDA 可选）
- opencc-python-reimplemented（首次数据预处理需要）
- NumPy

## 参考

基于序列到序列学习（Sequence to Sequence Learning with Neural Networks, Sutskever et al., 2014）实现，原始参考 LSTM 代码来自 [pytorch_peot_rnn](https://github.com/zhouzhou9/Pytorch_NLP/tree/main/pytorch_peot_rnn-main)，本版本将其重构为 Encoder-Decoder 架构。
