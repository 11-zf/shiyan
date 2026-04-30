import os
import re
import numpy as np
import pandas as pd
from collections import Counter
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ===================== 1. 超参数配置（完全按照你的实验方案） =====================
# 数据配置
MAX_VOCAB_SIZE = 20000    # 词表大小
MAX_LEN = 200             # 文本最大长度
BATCH_SIZE = 128          # 批次大小
DATA_PATH = "/home/NLP/exp1/data/train_set.csv"

# 模型配置
EMBEDDING_DIM = 128       # 词向量维度
HIDDEN_DIM = 128          # RNN隐藏层维度
NUM_LAYERS = 1            # RNN层数
NUM_CLASSES = 14          # 新闻分类类别数
USE_GRU = False           # True=GRU, False=LSTM
BIDIRECTIONAL = True      # 双向RNN

# 训练配置
EPOCHS = 20
LR = 1e-3
CLIP_GRAD = 5.0           # 梯度裁剪阈值
PATIENCE = 3              # 早停等待轮数
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 2. 数据预处理 & 词表构建 =====================
def tokenize(text):
    """简单分词：按空格分割"""
    return str(text).split()

def build_vocab(texts, max_vocab_size):
    """构建词表：PAD=0, UNK=1"""
    all_tokens = []
    for text in texts:
        all_tokens.extend(tokenize(text))
    
    # 统计词频
    counter = Counter(all_tokens)
    vocab = [word for word, cnt in counter.most_common(max_vocab_size - 2)]
    
    # 构建词→索引
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word in vocab:
        word2idx[word] = len(word2idx)
    
    return word2idx

def text_to_sequence(text, word2idx, max_len):
    """文本转索引序列 + 填充/截断"""
    tokens = tokenize(text)
    sequence = [word2idx.get(token, 1) for token in tokens]  # UNK=1
    
    # 填充/截断
    if len(sequence) < max_len:
        sequence += [0] * (max_len - len(sequence))  # PAD=0
    else:
        sequence = sequence[:max_len]
    
    return sequence

# ===================== 3. 数据集类 =====================
class NewsDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.LongTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

# ===================== 4. RNN模型（LSTM/GRU） =====================
class RNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, bidirectional, use_gru):
        super(RNNTextClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # RNN层：LSTM / GRU
        self.use_gru = use_gru
        self.bidirectional = bidirectional
        rnn_class = nn.GRU if use_gru else nn.LSTM
        self.rnn = rnn_class(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # 分类全连接层
        self.hidden_dim = hidden_dim
        self.direction = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * self.direction, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # x: [batch, seq_len]
        embed = self.embedding(x)  # [batch, seq_len, embed_dim]
        
        # RNN前向
        out, _ = self.rnn(embed)  # [batch, seq_len, hidden*direction]
        
        # 取最后一个时刻的隐藏状态
        out = out[:, -1, :]  # [batch, hidden*direction]
        out = self.dropout(out)
        
        # 分类
        logits = self.fc(out)
        return logits

# ===================== 5. 训练&验证函数 =====================
def train_epoch(model, loader, criterion, optimizer, clip_grad, device):
    model.train()
    total_loss = 0
    
    for seq, label in loader:
        seq, label = seq.to(device), label.to(device)
        optimizer.zero_grad()
        
        logits = model(seq)
        loss = criterion(logits, label)
        
        loss.backward()
        # 梯度裁剪（RNN必须加）
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for seq, label in loader:
            seq, label = seq.to(device), label.to(device)
            logits = model(seq)
            loss = criterion(logits, label)
            
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            total_loss += loss.item()
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    return total_loss / len(loader), acc, f1

# ===================== 主程序 =====================
if __name__ == "__main__":
    # 1. 加载数据（核心修正：适配制表符分隔、正确列名）
    print("加载数据...")
    # 关键修正1：使用\t作为分隔符，解决列名合并问题
    df = pd.read_csv(DATA_PATH, sep='\t')
    # 关键修正2：打印列名验证，避免后续报错
    print("CSV列名：", df.columns.tolist())
    
    # 关键修正3：根据数据集实际列名读取（label和text）
    texts = df["text"].values
    labels = df["label"].values
    
    # 2. 训练集/验证集划分
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.1, random_state=42
    )
    
    # 3. 构建词表
    print("构建词表...")
    word2idx = build_vocab(train_texts, MAX_VOCAB_SIZE)
    vocab_size = len(word2idx)
    print(f"词表大小：{vocab_size}")

    # ========== 新增：保存词表到文件 ==========
    import json
    with open("/home/NLP/exp1/RNN/vocab.json", "w", encoding="utf-8") as f:
        json.dump(word2idx, f, ensure_ascii=False, indent=2)
    # ==========================================
    
    # 4. 文本转序列
    print("文本序列化...")
    train_seqs = [text_to_sequence(t, word2idx, MAX_LEN) for t in train_texts]
    val_seqs = [text_to_sequence(t, word2idx, MAX_LEN) for t in val_texts]
    
    # 5. 构建DataLoader
    train_dataset = NewsDataset(train_seqs, train_labels)
    val_dataset = NewsDataset(val_seqs, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 6. 初始化模型
    model = RNNTextClassifier(
        vocab_size=vocab_size,
        embed_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        bidirectional=BIDIRECTIONAL,
        use_gru=USE_GRU
    ).to(DEVICE)
    
    # 7. 损失函数 & 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 8. 早停配置
    best_val_loss = float('inf')
    patience_counter = 0
    
    # 9. 开始训练
    print("开始训练...")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, CLIP_GRAD, DEVICE)
        val_loss, val_acc, val_f1 = eval_epoch(model, val_loader, criterion, DEVICE)
        
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        # 早停逻辑
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "/home/NLP/exp1/RNN/best_rnn_model.pth")
            print("保存最优模型！")
        else:
            patience_counter += 1
            print(f"早停计数：{patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print("验证集loss未下降，触发早停！")
                break
    
    print("训练完成！最优模型已保存为 best_rnn_model.pth")