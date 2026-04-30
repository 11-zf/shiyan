import os
import json
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ===================== 必须和训练时完全一致 =====================
MAX_VOCAB_SIZE = 20000
MAX_LEN = 200
BATCH_SIZE = 128
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
NUM_CLASSES = 14
USE_GRU = False
BIDIRECTIONAL = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 路径
TRAIN_PATH = "/home/NLP/exp1/train_set.csv"
TEST_PATH = "/home/NLP/exp1/test_a.csv"
MODEL_PATH = "/home/NLP/exp1/best_rnn_model.pth"
VOCAB_PATH = "/home/NLP/exp1/vocab.json"
SUBMIT_PATH = "/home/NLP/exp1/test_a_submit.csv"
REPORT_PATH = "/home/NLP/exp1/accuracy_report.txt"  # 报告保存路径

# ===================== 工具函数 =====================
def tokenize(text):
    return str(text).split()

def text_to_sequence(text, word2idx, max_len):
    tokens = tokenize(text)
    sequence = [word2idx.get(token, 1) for token in tokens]
    if len(sequence) < max_len:
        sequence += [0] * (max_len - len(sequence))
    else:
        sequence = sequence[:max_len]
    return sequence

# ===================== 数据集类 =====================
class TextDataset(Dataset):
    def __init__(self, sequences, labels=None):
        self.sequences = torch.LongTensor(sequences)
        self.labels = torch.LongTensor(labels) if labels is not None else None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx]

# ===================== 模型结构 =====================
class RNNTextClassifier(torch.nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, bidirectional, use_gru):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.use_gru = use_gru
        self.bidirectional = bidirectional
        rnn_class = torch.nn.GRU if use_gru else torch.nn.LSTM
        self.rnn = rnn_class(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        self.direction = 2 if bidirectional else 1
        self.fc = torch.nn.Linear(hidden_dim * self.direction, num_classes)
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, x):
        embed = self.embedding(x)
        out, _ = self.rnn(embed)
        out = out[:, -1, :]
        out = self.dropout(out)
        logits = self.fc(out)
        return logits

# ===================== 主函数 =====================
def main():
    print("="*50)
    print("1. 加载词表与模型")
    # 1. 加载训练时的词表
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        word2idx = json.load(f)
    vocab_size = len(word2idx)
    print(f"词表大小: {vocab_size}")

    # 2. 加载模型
    model = RNNTextClassifier(
        vocab_size=vocab_size,
        embed_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        bidirectional=BIDIRECTIONAL,
        use_gru=USE_GRU
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("模型加载完成！")

    # ==============================================
    # 🔍 第一部分：计算验证集准确率（和训练日志一致）
    # ==============================================
    print("\n" + "="*50)
    print("2. 计算验证集准确率")
    # 加载训练集，划分10%验证集（和训练时完全一致）
    train_df = pd.read_csv(TRAIN_PATH, sep='\t')
    all_texts = train_df["text"].values
    all_labels = train_df["label"].values

    # 划分验证集（random_state=42 保证和训练时一致）
    _, val_texts, _, val_labels = train_test_split(
        all_texts, all_labels, test_size=0.1, random_state=42
    )

    # 验证集序列化
    val_seqs = [text_to_sequence(t, word2idx, MAX_LEN) for t in val_texts]
    val_dataset = TextDataset(val_seqs, val_labels)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 验证集预测
    val_preds = []
    val_true = []
    with torch.no_grad():
        for seq, label in val_loader:
            seq = seq.to(DEVICE)
            logits = model(seq)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            val_preds.extend(preds)
            val_true.extend(label.numpy())

    # 计算指标
    val_acc = accuracy_score(val_true, val_preds)
    val_f1 = f1_score(val_true, val_preds, average='macro')
    cls_report = classification_report(val_true, val_preds, digits=4)

    print(f"验证集准确率 (Accuracy): {val_acc:.4f}")
    print(f"验证集 F1 分数 (Macro): {val_f1:.4f}")
    print("\n详细分类报告：")
    print(cls_report)
    print("="*50)

    # ===================== 生成准确率指标报告文件 =====================
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("="*50 + "\n")
        f.write("          新闻文本分类模型准确率指标报告\n")
        f.write("="*50 + "\n\n")
        f.write(f"模型结构: 双向LSTM\n")
        f.write(f"词表大小: {vocab_size}\n")
        f.write(f"序列长度: {MAX_LEN}\n\n")
        f.write(f"验证集准确率 (Accuracy): {val_acc:.4f}\n")
        f.write(f"验证集 Macro F1 分数  : {val_f1:.4f}\n\n")
        f.write("="*50 + "\n")
        f.write("详细分类报告：\n")
        f.write(cls_report)
        f.write("\n")
        f.write("="*50 + "\n")
        f.write("报告已自动生成 | 实验完成\n")

    print(f"\n✅ 准确率报告已保存到: {REPORT_PATH}")

    # ==============================================
    # 🚀 第二部分：无标签测试集预测，生成提交文件
    # ==============================================
    print("\n" + "="*50)
    print("3. 无标签测试集预测")
    # 加载测试集
    test_df = pd.read_csv(TEST_PATH, sep='\t')
    test_texts = test_df["text"].values
    print(f"测试集数量: {len(test_texts)}")

    # 测试集序列化
    test_seqs = [text_to_sequence(t, word2idx, MAX_LEN) for t in test_texts]
    test_dataset = TextDataset(test_seqs)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 测试集预测
    test_preds = []
    with torch.no_grad():
        for seq in test_loader:
            seq = seq.to(DEVICE)
            logits = model(seq)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            test_preds.extend(preds)

    # 生成提交文件
    test_df["label"] = test_preds
    test_df[["label"]].to_csv(SUBMIT_PATH, index=False, header=True)
    print(f"预测完成，提交文件已保存到: {SUBMIT_PATH}")
    print("="*50)

if __name__ == "__main__":
    main()