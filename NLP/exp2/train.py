import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.optim import AdamW
from dataset import AddressDataset
from model import AddressModel
from seqeval.metrics import classification_report
from collections import Counter
import os

# ===================== 固定参数 =====================
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-3
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH = "/home/NLP/exp2"
os.makedirs(SAVE_PATH, exist_ok=True)

# 标签集
tags = [
    'O',
    'B-prov', 'I-prov', 'E-prov',
    'B-city', 'I-city', 'E-city',
    'B-district', 'I-district', 'E-district',
    'B-town', 'I-town', 'E-town',
    'B-road', 'I-road', 'E-road',
    'B-roadno', 'I-roadno', 'E-roadno',
    'B-poi', 'I-poi', 'E-poi',
    'B-building', 'I-building', 'E-building',
    'B-floor', 'I-floor', 'E-floor',
    'B-room', 'I-room', 'E-room'
]
label2id = {t: i for i, t in enumerate(tags)}
id2label = {i: t for i, t in enumerate(tags)}

train_losses = []
dev_f1s = []

# 自定义 collate_fn 确保 batch 正确堆叠
def collate_fn(batch):
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }

# ===================== 【核心】完全自定义词表 + 断连网 =====================
def build_vocab(file_path, min_freq=1):
    counter = Counter()
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                char = line.split()[0]
                counter.update([char])
            except:
                continue
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]']
    for char, freq in counter.items():
        if freq >= min_freq:
            vocab.append(char)
    word2id = {c: i for i, c in enumerate(vocab)}
    return word2id

class SimpleTokenizer:
    def __init__(self, word2id, max_len=128):
        self.word2id = word2id
        self.max_len = max_len
        self.pad_token_id = word2id['[PAD]']
        self.unk_token_id = word2id['[UNK]']

    def encode(self, text):
        ids = [self.word2id['[CLS]']]
        for c in text:
            ids.append(self.word2id.get(c, self.unk_token_id))
        ids.append(self.word2id['[SEP]'])
        if len(ids) > self.max_len:
            ids = ids[:self.max_len]
        else:
            ids += [self.pad_token_id] * (self.max_len - len(ids))
        return ids

    def __call__(self, text, return_tensors=None, **kwargs):
        # 处理单个字符串
        ids = self.encode(text)
        mask = [1 if x != self.pad_token_id else 0 for x in ids]
        
        if return_tensors == 'pt':
            return {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.tensor([mask])
            }
        return {"input_ids": ids, "attention_mask": mask}

# ===================== 训练主函数 =====================
def train():
    print("正在构建本地词表...")
    word2id = build_vocab("/home/NLP/exp2/data/train.txt")
    vocab_size = len(word2id)
    tokenizer = SimpleTokenizer(word2id, MAX_LEN)
    print(f"词表大小: {vocab_size}")

    train_dataset = AddressDataset("/home/NLP/exp2/data/train.txt", tokenizer, label2id, MAX_LEN)
    dev_dataset = AddressDataset("/home/NLP/exp2/data/dev.txt", tokenizer, label2id, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    model = AddressModel(
        vocab_size=vocab_size,
        num_tags=len(tags)
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LR)
    best_f1 = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            # 调试信息：检查数据形状
            if batch_idx == 0:
                print(f"Debug - input_ids shape: {input_ids.shape}")
                print(f"Debug - attention_mask shape: {attention_mask.shape}")
                print(f"Debug - labels shape: {labels.shape}")
                print(f"Debug - labels unique values: {torch.unique(labels)}")
                print(f"Debug - num_tags: {len(tags)}")

            loss = model(input_ids, attention_mask, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")

        # 验证
        model.eval()
        trues, preds = [], []
        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)
                pred_seqs = model(input_ids, attention_mask)

                for i in range(len(input_ids)):
                    # 使用 attention_mask 来过滤 padding 位置
                    mask = attention_mask[i].cpu().numpy()
                    true_seq = [id2label[labels[i][j].item()] for j in range(len(labels[i])) if mask[j] == 1]
                    pred_seq = [id2label[p] for p in pred_seqs[i]]
                    trues.append(true_seq)
                    preds.append(pred_seq)

        f1 = classification_report(trues, preds, output_dict=True)['micro avg']['f1-score']
        dev_f1s.append(f1)
        print(f"Dev F1: {f1:.4f}\n")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(SAVE_PATH, "best_model.pt"))
            print("✅ 最优模型已保存")

    # 画图
    epochs = list(range(1, EPOCHS+1))
    plt.figure(figsize=(10,4))
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.title('Loss Curve')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(SAVE_PATH, 'loss.png'))
    plt.close()

    plt.figure(figsize=(10,4))
    plt.plot(epochs, dev_f1s, color='r', label='Dev F1')
    plt.title('F1 Curve')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(SAVE_PATH, 'f1.png'))
    plt.close()
    print("🎉 训练完成！")

if __name__ == "__main__":
    train()