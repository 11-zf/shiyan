# import torch
# from model import AddressModel
# from collections import Counter

# # ===================== 【必须和训练完全一致】 =====================
# MAX_LEN = 128
# EMBED_DIM = 128
# LSTM_HIDDEN = 256
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # 标签集合
# tags = [
#     'O',
#     'B-prov', 'I-prov', 'E-prov',
#     'B-city', 'I-city', 'E-city',
#     'B-district', 'I-district', 'E-district',
#     'B-town', 'I-town', 'E-town',
#     'B-road', 'I-road', 'E-road',
#     'B-roadno', 'I-roadno', 'E-roadno',
#     'B-poi', 'I-poi', 'E-poi',
#     'B-building', 'I-building', 'E-building',
#     'B-floor', 'I-floor', 'E-floor',
#     'B-room', 'I-room', 'E-room'
# ]
# label2id = {t: i for i, t in enumerate(tags)}
# id2label = {i: t for i, t in enumerate(tags)}

# # ===================== 词表构建（和训练一模一样） =====================
# def build_vocab(file_path, min_freq=1):
#     counter = Counter()
#     with open(file_path, 'r', encoding='utf-8') as f:
#         lines = f.read().splitlines()
#         for line in lines:
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 char = line.split()[0]
#                 counter.update([char])
#             except:
#                 continue
#     vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]']
#     for char, freq in counter.items():
#         if freq >= min_freq:
#             vocab.append(char)
#     word2id = {c: i for i, c in enumerate(vocab)}
#     return word2id

# class SimpleTokenizer:
#     def __init__(self, word2id, max_len=128):
#         self.word2id = word2id
#         self.max_len = max_len
#         self.pad_token_id = word2id['[PAD]']
#         self.unk_token_id = word2id['[UNK]']

#     def encode(self, text):
#         ids = [self.word2id['[CLS]']]
#         for c in text:
#             ids.append(self.word2id.get(c, self.unk_token_id))
#         ids.append(self.word2id['[SEP]'])
#         if len(ids) > self.max_len:
#             ids = ids[:self.max_len]
#         else:
#             ids += [self.pad_token_id] * (self.max_len - len(ids))
#         return ids

#     def __call__(self, text_list, return_tensors=None):
#         input_ids = []
#         attention_mask = []
#         for text in text_list:
#             ids = self.encode(text)
#             mask = [1 if x != self.pad_token_id else 0 for x in ids]
#             input_ids.append(ids)
#             attention_mask.append(mask)
#         if return_tensors == 'pt':
#             return {
#                 "input_ids": torch.tensor(input_ids).to(DEVICE),
#                 "attention_mask": torch.tensor(attention_mask).to(DEVICE)
#             }
#         return {"input_ids": input_ids, "attention_mask": attention_mask}

# # ===================== 加载模型 =====================
# def load_model_and_tokenizer():
#     print("正在构建词表...")
#     word2id = build_vocab("/home/NLP/exp2/data/train.txt")
#     vocab_size = len(word2id)
#     tokenizer = SimpleTokenizer(word2id, MAX_LEN)

#     print("正在加载模型...")
#     model = AddressModel(
#         vocab_size=vocab_size,
#         num_tags=len(tags),
#         embed_dim=EMBED_DIM,
#         lstm_hidden=LSTM_HIDDEN
#     ).to(DEVICE)

#     model.load_state_dict(torch.load("/home/NLP/exp2/best_model.pt", map_location=DEVICE))
#     model.eval()
#     print("模型加载完成！\n")
#     return model, tokenizer

# # ===================== 单句预测 =====================
# def predict_text(text, model, tokenizer):
#     model.eval()
#     with torch.no_grad():
#         inputs = tokenizer([text], return_tensors='pt')
#         pred_seqs = model(**inputs)
#         pred_ids = pred_seqs[0]

#         pred_labels = []
#         for i, pid in enumerate(pred_ids):
#             if i == 0: continue
#             if i >= len(text) + 1: break
#             pred_labels.append(id2label[pid])
    
#     return list(zip(text, pred_labels))

# # ===================== 【批量预测测试集】 =====================
# def predict_test_file(
#     test_path="/home/NLP/exp2/data/final_test.txt",    
#     out_path="/home/NLP/exp2/test_result.txt"    # 输出结果
# ):
#     model, tokenizer = load_model_and_tokenizer()

#     # 读取测试集（每行一句话）
#     with open(test_path, 'r', encoding='utf-8') as f:
#         sentences = [line.strip() for line in f if line.strip()]

#     all_results = []
#     for idx, sent in enumerate(sentences):
#         print(f"正在预测 {idx+1}/{len(sentences)}: {sent}")
#         pred = predict_text(sent, model, tokenizer)
#         for ch, tag in pred:
#             all_results.append(f"{ch} {tag}")
#         all_results.append("")  # 空行分隔

#     # 写入文件
#     with open(out_path, 'w', encoding='utf-8') as f:
#         f.write("\n".join(all_results))

#     print(f"\n✅ 全部预测完成！结果已保存到：{out_path}")

# # ===================== 运行 =====================
# if __name__ == "__main__":
#     # 1. 批量预测测试集（你要的功能）
#     predict_test_file()

import torch
from model import AddressModel
from collections import Counter

# ===================== 【和训练保持完全一致】 =====================
MAX_LEN = 128
EMBED_DIM = 128
LSTM_HIDDEN = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 标签集合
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

# ===================== 词表构建（和训练一模一样） =====================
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

    def __call__(self, text_list, return_tensors=None):
        input_ids = []
        attention_mask = []
        for text in text_list:
            ids = self.encode(text)
            mask = [1 if x != self.pad_token_id else 0 for x in ids]
            input_ids.append(ids)
            attention_mask.append(mask)
        if return_tensors == 'pt':
            return {
                "input_ids": torch.tensor(input_ids).to(DEVICE),
                "attention_mask": torch.tensor(attention_mask).to(DEVICE)
            }
        return {"input_ids": input_ids, "attention_mask": attention_mask}

# ===================== 加载模型 =====================
def load_model_and_tokenizer():
    print("正在构建词表...")
    word2id = build_vocab("/home/NLP/exp2/data/train.txt")
    vocab_size = len(word2id)
    tokenizer = SimpleTokenizer(word2id, MAX_LEN)

    print("正在加载模型...")
    model = AddressModel(
        vocab_size=vocab_size,
        num_tags=len(tags),
        embed_dim=EMBED_DIM,
        lstm_hidden=LSTM_HIDDEN
    ).to(DEVICE)

    model.load_state_dict(torch.load("/home/NLP/exp2/best_model.pt", map_location=DEVICE))
    model.eval()
    print("模型加载完成！\n")
    return model, tokenizer

# ===================== 单句预测（返回标签序列） =====================
def predict_tags(text, model, tokenizer):
    model.eval()
    with torch.no_grad():
        inputs = tokenizer([text], return_tensors='pt')
        pred_seqs = model(**inputs)
        pred_ids = pred_seqs[0]

        pred_labels = []
        for i, pid in enumerate(pred_ids):
            if i == 0: continue  # 跳过CLS
            if i >= len(text) + 1: break  # 只取到句子长度
            pred_labels.append(id2label[pid])
    
    return " ".join(pred_labels)  # 标签用空格分隔

# ===================== 【从 CoNLL 格式文件提取文本并预测】 =====================
def predict_conll_file(
    conll_path="/home/NLP/exp2/data/dev.txt",
    out_path="/home/NLP/exp2/队伍名_addr_parsing_run1.txt"
):
    """
    从 CoNLL 格式文件（如 dev.txt）中提取文本，预测后生成提交格式文件
    """
    model, tokenizer = load_model_and_tokenizer()
    sep = "\u0001"
    
    # 读取 CoNLL 格式文件，提取文本
    print(f"正在读取 {conll_path}...")
    sentences = []
    with open(conll_path, 'r', encoding='utf-8') as f:
        sentence = []
        for line in f:
            line = line.strip()
            if not line:
                if sentence:
                    sentences.append(''.join(sentence))
                    sentence = []
            else:
                parts = line.split()
                if len(parts) >= 1:
                    sentence.append(parts[0])
        if sentence:
            sentences.append(''.join(sentence))
    
    print(f"共提取 {len(sentences)} 条样本，开始预测...")
    
    # 预测并生成提交文件
    output_lines = []
    for idx, text in enumerate(sentences):
        if idx % 100 == 0:
            print(f"已预测 {idx}/{len(sentences)} 条")
        tags_str = predict_tags(text, model, tokenizer)
        data_id = str(idx + 1)
        line = f"{data_id}{sep}{text}{sep}{tags_str}"
        output_lines.append(line)
    
    # 写入文件
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write("\n".join(output_lines))
    
    print(f"\n✅ 预测文件已生成！路径：{out_path}")
    print(f"共 {len(output_lines)} 条样本")
    print("文件格式示例：")
    print(output_lines[0])

# ===================== 【生成比赛提交格式文件】 =====================
def generate_submission_file(
    test_path="/home/NLP/exp2/data/final_test.txt",  
    out_path="/home/NLP/exp2/队伍名_addr_parsing_run1.txt" 
):
    model, tokenizer = load_model_and_tokenizer()
    sep = "\u0001"  # 比赛要求的分隔符

    
    all_lines = []
    with open(test_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # 支持两种格式：用\x01分隔 或 用空格分隔
            if '\x01' in line:
                parts = line.split('\x01', 1)
            else:
                parts = line.split(maxsplit=1)
                
            if len(parts) == 2:
                data_id, text = parts
            else:
                # 如果没有分隔符，使用行号作为 ID
                data_id = str(len(all_lines)+1)
                text = parts[0]
            all_lines.append((data_id, text))

    print(f"共加载 {len(all_lines)} 条数据，开始预测...")
    output_lines = []
    for idx, (data_id, text) in enumerate(all_lines):
        if idx % 1000 == 0:
            print(f"已预测 {idx}/{len(all_lines)} 条")
        tags_str = predict_tags(text, model, tokenizer)
       
        line = f"{data_id}{sep}{text}{sep}{tags_str}"
        output_lines.append(line)

    # 写入文件（UTF-8 无BOM）
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        f.write("\n".join(output_lines))

    print(f"\n✅ 提交文件已生成！路径：{out_path}")
    print("文件格式示例：")
    print(output_lines[0])

# ===================== 运行 =====================
if __name__ == "__main__":
    import sys
    
    # 根据参数决定预测哪个文件
    if len(sys.argv) > 1 and sys.argv[1] == "dev":
        # 预测 dev.txt 用于评估
        predict_conll_file(
            conll_path="/home/NLP/exp2/data/dev.txt",
            out_path="/home/NLP/exp2/队伍名_addr_parsing_run1.txt"
        )
    else:
        # 默认预测测试集
        generate_submission_file()

    