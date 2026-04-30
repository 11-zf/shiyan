import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class AddressDataset(Dataset):
    def __init__(self, file_path, tokenizer, label2id, max_len=128):
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len
        self.sentences, self.labels = self.read_conll(file_path)

    def read_conll(self, file_path):
        sentences = []
        labels = []
        with open(file_path, 'r', encoding='utf-8') as f:
            sentence = []
            label = []
            for line in f:
                line = line.strip()
                if not line: # 空行代表一句话结束
                    if sentence:
                        sentences.append(sentence)
                        labels.append(label)
                        sentence = []
                        label = []
                else:
                    # CCKS数据通常是 "字 标签" 或者 "字\t标签"
                    splits = line.split() 
                    if len(splits) == 2:
                        char, tag = splits
                        sentence.append(char)
                        label.append(tag)
            # 处理文件末尾没有空行的情况
            if sentence:
                sentences.append(sentence)
                labels.append(label)
        return sentences, labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        word_labels = self.labels[idx]

        # 将句子合并成字符串
        text = ''.join(sentence)
        
        # 使用Tokenizer进行编码
        encoding = self.tokenizer(text)
        
        # 获取 input_ids 和 attention_mask
        if isinstance(encoding, dict):
            input_ids = encoding['input_ids']
            attention_mask = encoding['attention_mask']
        else:
            input_ids = encoding
            attention_mask = [1 if x != self.tokenizer.pad_token_id else 0 for x in input_ids]

        # 对齐标签
        # 先处理原始标签（每个字符对应一个标签）
        labels = [self.label2id.get(l, 0) for l in word_labels]  # 未知标签使用 0 (O)
        
        # 计算实际文本长度（不包括 [CLS] 和 [SEP]）
        text_len = len(labels)
        
        # 添加 [CLS] 对应的标签（使用 0，但会被 mask 忽略）
        labels = [0] + labels
        
        # 添加 [SEP] 对应的标签
        labels.append(0)
        
        # 填充到 max_len（使用 0 填充）
        if len(labels) < self.max_len:
            labels = labels + [0] * (self.max_len - len(labels))
        elif len(labels) > self.max_len:
            labels = labels[:self.max_len]

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }