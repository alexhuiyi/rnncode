class Config:
    def __init__(self):
        # 数据路径
        self.data_dir = './data/'
        self.data_path = './data/peot.txt'
        self.pickle_path = './data/tang.npz'
        self.load_path = './checkpoints/seq2seq.pt'
        self.save_path = './checkpoints/seq2seq.pt'

        # 控制开关
        # HPC 训练：do_train=True, do_test=True, do_load_model=False, do_predict=False
        # 本地预测：do_train=False, do_test=False, do_predict=True, do_load_model=True
        self.do_train = True
        self.do_test = True
        self.do_predict = False
        self.do_load_model = False

        # 训练参数
        self.num_epoch = 50
        self.batch_size = 128
        self.lr = 1e-3
        self.weight_decay = 1e-4
        self.max_len = 125
        self.max_gen_len = 200

        # 模型参数
        self.embedding_dim = 300
        self.hidden_dim = 256
        self.num_layers = 2
        self.dropout = 0.3
