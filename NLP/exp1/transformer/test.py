import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import pickle

# ===================== 超参数 =====================
MAX_LEN = 256
BATCH_SIZE = 16
NUM_CLASSES = 14
VOCAB_SIZE = 8000
EMBED_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 路径 =====================
TEST_PATH = "/home/NLP/exp1/data/test_a.csv"
MODEL_PATH = "/home/NLP/exp1/transformer/best_transformer.pth"
VOCAB_PATH = "/home/NLP/exp1/transformer/vocab.pkl"
SUBMIT_PATH = "/home/NLP/exp1/transformer/transformer_submit.csv"

# ===================== 词典类（必须和训练一致） =====================
class Vocab:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>":0, "<UNK>":1}
        self.idx = 2

    def encode(self, text, max_len):
        tokens = list(str(text))[:max_len]
        ids = [self.word2idx.get(w,1) for w in tokens]
        ids += [0]*(max_len-len(ids))
        return torch.tensor(ids, dtype=torch.long)

# ===================== 数据集 =====================
class NewsDataset(Dataset):
    def __init__(self, texts, vocab=None, max_len=256):
        self.texts = texts
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = self.vocab.encode(text, self.max_len)
        return ids

# ===================== 模型（必须和训练一致） =====================
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, MAX_LEN, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=8, dim_feedforward=512, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x) + self.pos_emb[:, :x.size(1), :]
        x = self.transformer(x)
        x = x[:, 0, :]
        return self.fc(x)

# ===================== 预测 =====================
def predict_test(model, loader, device):
    model.eval()
    test_preds = []
    with torch.no_grad():
        for ids in loader:
            out = model(ids.to(device))
            pred = torch.argmax(out, dim=1).cpu().numpy()
            test_preds.extend(pred)
    return test_preds

# ===================== 主测试程序 =====================
if __name__ == "__main__":
    print("测试模式")
    print("使用设备:", DEVICE)

    # 加载词典
    with open(VOCAB_PATH, 'rb') as f:
        vocab = pickle.load(f)
    print("词典加载完成")

    # 加载模型
    model = TransformerClassifier(VOCAB_SIZE, EMBED_DIM, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print("模型加载完成")

    # 加载测试集
    test_df = pd.read_csv(TEST_PATH, sep="\t")
    test_ds = NewsDataset(test_df["text"].values, vocab, MAX_LEN)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 预测
    test_preds = predict_test(model, test_loader, DEVICE)

    # 生成提交文件
    test_df["label"] = test_preds
    test_df[["label"]].to_csv(SUBMIT_PATH, index=False)

    print("\n✅ 测试完成！提交文件已保存：", SUBMIT_PATH)