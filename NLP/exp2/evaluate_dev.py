# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report

# ===================== 路径配置（你不用改）=====================
DEV_PATH = "/home/NLP/exp2/data/dev.txt"                 
SUBMIT_PATH = "/home/NLP/exp2/队伍名_addr_parsing_run1.txt"  # 你的预测结果
SAVE_PATH = "/home/NLP/exp2/evaluate"
os.makedirs(SAVE_PATH, exist_ok=True)

# 合法标签列表
VALID_TAGS = {
    'O',
    'B-prov','I-prov','E-prov',
    'B-city','I-city','E-city',
    'B-district','I-district','E-district',
    'B-town','I-town','E-town',
    'B-road','I-road','E-road',
    'B-roadno','I-roadno','E-roadno',
    'B-poi','I-poi','E-poi',
    'B-building','I-building','E-building',
    'B-floor','I-floor','E-floor',
    'B-room','I-room','E-room'
}

# ===================== 1. 读取 dev.txt 真实标签 =====================
def read_dev_conll(file_path):
    sentences = []
    labels = []
    with open(file_path, 'r', encoding='utf-8') as f:
        sent = []
        lab = []
        for line in f:
            line = line.strip()
            if not line:
                if sent:
                    sentences.append(sent)
                    labels.append(lab)
                    sent = []
                    lab = []
            else:
                char, tag = line.split()
                sent.append(char)
                lab.append(tag)
        if sent:
            sentences.append(sent)
            labels.append(lab)
    return sentences, labels

# ===================== 2. 读取你的提交文件 =====================
def read_submit(file_path):
    submit_labels = []
    errors = []
    line_num = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line_num += 1
            line = line.strip()
            if not line:
                continue

            # 按 \u0001 或 \t 分割（兼容两种）
            if '\u0001' in line:
                parts = line.split('\u0001')
            else:
                parts = line.split('\t')

            if len(parts) != 3:
                errors.append(f"第{line_num}行：格式错误，必须是3列")
                continue

            idx, text, pred_str = parts
            pred_tags = pred_str.strip().split()

            # 检查长度
            if len(pred_tags) != len(text):
                errors.append(f"第{line_num}行：标签长度与文本长度不匹配")

            # 检查非法标签
            for t in pred_tags:
                if t not in VALID_TAGS:
                    errors.append(f"第{line_num}行：发现非法标签 {t}")

            submit_labels.append(pred_tags)

    return submit_labels, errors

# ===================== 3. 开始评估 =====================
if __name__ == "__main__":
    print("=" * 50)
    print("  CCKS2021 地址要素解析 - 本地验证评估（dev.txt）")
    print("=" * 50)

    # 读取真实标签
    print("正在读取 dev.txt...")
    _, y_true = read_dev_conll(DEV_PATH)
    print(f"✅ 加载 dev.txt 完成，共 {len(y_true)} 条样本")
    
    # 调试：打印前3个样本的长度
    print("\n🔍 [调试] y_true 前3个样本的标签数量:")
    for i in range(min(3, len(y_true))):
        print(f"   样本{i+1}: {len(y_true[i])} 个标签")

    # 读取预测标签 + 格式检查
    print("\n正在读取预测文件...")
    y_pred, errors = read_submit(SUBMIT_PATH)
    print(f"✅ 加载预测文件完成，共 {len(y_pred)} 条样本")
    
    # 调试：打印前3个样本的长度
    print("\n🔍 [调试] y_pred 前3个样本的标签数量:")
    for i in range(min(3, len(y_pred))):
        print(f"   样本{i+1}: {len(y_pred[i])} 个标签")

    # 输出格式错误
    if len(errors) > 0:
        print("\n❌ 发现格式错误：")
        for e in errors[:10]:
            print(" -", e)
        print("请修复后再评估！")
        exit()
    else:
        print("\n✅ 格式检查全部通过！")

    # 对齐数量
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    # 计算指标
    print("正在计算评估指标...")
    p = precision_score(y_true, y_pred)
    print(f"Precision 计算完成: {p:.4f}")
    r = recall_score(y_true, y_pred)
    print(f"Recall 计算完成: {r:.4f}")
    f1 = f1_score(y_true, y_pred)
    print(f"F1 计算完成: {f1:.4f}")

    print("\n" + "="*50)
    print("           评估结果")
    print("="*50)
    print(f"精确率 Precision = {p:.4f}")
    print(f"召回率 Recall    = {r:.4f}")
    print(f"Micro-F1        = {f1:.4f}")
    print("="*50)

    # 保存报告
    report = classification_report(y_true, y_pred, digits=4)
    with open(os.path.join(SAVE_PATH, "dev_evaluation_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Precision: {p:.4f}\nRecall: {r:.4f}\nMicro-F1: {f1:.4f}\n\n")
        f.write(report)
    print("\n📄 评估报告已保存：dev_evaluation_report.txt")

    # ===================== 画评估柱状图 =====================
    plt.rcParams["font.family"] = ["DejaVu Sans", "SimHei", "WenQuanYi Zen Hei"]
    metrics = ['精确率', '召回率', 'Micro-F1']
    values = [p, r, f1]
    colors = ['#3498db', '#2ecc71', '#e74c3c']

    plt.figure(figsize=(6, 5))
    plt.bar(metrics, values, color=colors)
    plt.ylim(0, 1.0)
    plt.title('基于 dev.txt 的模型评估结果', fontsize=14)
    plt.ylabel('分数', fontsize=12)
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_PATH, "dev_evaluation.png"), dpi=300)
    plt.close()
    print("📊 评估图表已保存：dev_evaluation.png")

    print("\n🎉 全部评估完成！")