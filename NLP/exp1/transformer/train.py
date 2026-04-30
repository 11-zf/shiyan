import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import pickle

# ===================== 固定随机种子 =====================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)

# ===================== 超参数 =====================
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
NUM_CLASSES = 14
VOCAB_SIZE = 8000
EMBED_DIM = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 路径 =====================
TRAIN_PATH = "/home/NLP/exp1/data/train_set.csv"
MODEL_SAVE_PATH = "/home/NLP/exp1/transformer/best_transformer.pth"
VOCAB_SAVE_PATH = "/home/NLP/exp1/transformer/vocab.pkl"
REPORT_PATH = "/home/NLP/exp1/transformer/transformer_report.txt"

os.makedirs("/home/NLP/exp1/transformer", exist_ok=True)

# ===================== 词典类 =====================
class Vocab:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>":0, "<UNK>":1}
        self.idx = 2

    def build(self, texts):
        from collections import Counter
        all_words = []
        for text in texts:
            all_words.extend(list(str(text)))
        counter = Counter(all_words).most_common(self.vocab_size-2)
        for word,_ in counter:
            self.word2idx[word] = self.idx
            self.idx +=1

    def encode(self, text, max_len):
        tokens = list(str(text))[:max_len]
        ids = [self.word2idx.get(w,1) for w in tokens]
        ids += [0]*(max_len-len(ids))
        return torch.tensor(ids, dtype=torch.long)

# ===================== 数据集 =====================
class NewsDataset(Dataset):
    def __init__(self, texts, labels=None, vocab=None, max_len=256):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        ids = self.vocab.encode(text, self.max_len)
        if self.labels is not None:
            return ids, torch.tensor(self.labels[idx], dtype=torch.long)
        return ids

# ===================== Transformer 模型 =====================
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

# ===================== 训练 =====================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for ids, label in tqdm(loader, desc="Training"):
        ids, label = ids.to(device), label.to(device)
        optimizer.zero_grad()
        out = model(ids)
        loss = criterion(out, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ===================== 评估 =====================
def eval_model(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for ids, label in loader:
            out = model(ids.to(device))
            pred = torch.argmax(out, dim=1).cpu().numpy()
            preds.extend(pred)
            labels.extend(label.numpy())
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, digits=4)
    return acc, f1, report

# ===================== 主训练程序 =====================
if __name__ == "__main__":
    print("训练模式")
    print("使用设备:", DEVICE)

    # 加载数据
    df = pd.read_csv(TRAIN_PATH, sep="\t")
    texts = df["text"].values
    labels = df["label"].values

    # 构建并保存词典
    vocab = Vocab(VOCAB_SIZE)
    vocab.build(texts)
    with open(VOCAB_SAVE_PATH, 'wb') as f:
        pickle.dump(vocab, f)
    print("词典已保存：", VOCAB_SAVE_PATH)

    # 划分数据集
    train_text, val_text, train_label, val_label = train_test_split(
        texts, labels, test_size=0.1, random_state=42
    )

    # 加载器
    train_ds = NewsDataset(train_text, train_label, vocab, MAX_LEN)
    val_ds = NewsDataset(val_text, val_label, vocab, MAX_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 模型
    model = TransformerClassifier(VOCAB_SIZE, EMBED_DIM, NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 开始训练
    best_f1 = 0
    for epoch in range(EPOCHS):
        loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        acc, f1, report = eval_model(model, val_loader, DEVICE)
        print(f"Epoch {epoch+1} | Loss: {loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("最优模型已保存！")

    # 保存报告
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"Best Acc: {acc:.4f}\nBest F1: {best_f1:.4f}\n\n{report}")

    print("\n✅ 训练完成！模型和词典已保存！")