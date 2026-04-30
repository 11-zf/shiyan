# BiLSTM+CRF地址要素解析实验

## 项目概述

这是一个基于BiLSTM+CRF（双向长短期记忆网络+条件随机场）的中文地址要素解析项目。该模型能够对中文地址文本进行序列标注，识别出地址中的各个组成部分，如省、市、区、街道等。

## 模型架构

- **模型类型**: BiLSTM+CRF（双向长短期记忆网络+条件随机场）
- **嵌入层**: 词嵌入维度128
- **LSTM层**: 双向LSTM，隐藏层维度256
- **输出层**: 线性层连接到标签空间
- **解码层**: CRF层进行序列解码
- **优化器**: AdamW
- **损失函数**: CRF负对数似然损失

## 数据集

- **训练数据**: `data/train.txt` - CoNLL格式的字符级标注数据
- **验证数据**: `data/dev.txt` - CoNLL格式的字符级标注数据
- **测试数据**: `data/final_test.txt` - 待预测的地址文本
- **标签体系**: 30个标签，包括：
  - `O` - 非地址要素
  - `B-prov/I-prov/E-prov` - 省份首/中/尾
  - `B-city/I-city/E-city` - 城市首/中/尾
  - `B-district/I-district/E-district` - 区县首/中/尾
  - `B-town/I-town/E-town` - 镇首/中/尾
  - `B-road/I-road/E-road` - 道路首/中/尾
  - `B-roadno/I-roadno/E-roadno` - 门牌号首/中/尾
  - `B-poi/I-poi/E-poi` - 兴趣点首/中/尾
  - `B-building/I-building/E-building` - 建筑物首/中/尾
  - `B-floor/I-floor/E-floor` - 楼层首/中/尾
  - `B-room/I-room/E-room` - 房间号首/中/尾

## 超参数配置

| 参数 | 值 |
|------|-----|
| 批次大小(BATCH_SIZE) | 16 |
| 学习率(LR) | 0.001 |
| 训练轮数(EPOCHS) | 10 |
| 词嵌入维度 | 128 |
| LSTM隐藏层维度 | 256 |
| 序列最大长度(MAX_LEN) | 128 |
| 最小词频 | 1 |

## 实验结果

### 性能指标

- **精确率(Precision)**: 89.17%
- **召回率(Recall)**: 71.52%
- **Micro-F1**: 79.38%

### 各类别详细性能

| 标签 | 精确率 | 召回率 | F1分数 | 样本数 |
|------|--------|--------|--------|--------|
| prov | 0.9937 | 0.9886 | 0.9912 | 963 |
| city | 0.9657 | 0.9617 | 0.9637 | 1200 |
| district | 0.9314 | 0.9195 | 0.9254 | 1417 |
| road | 0.9186 | 0.9267 | 0.9226 | 1242 |
| roadno | 0.9617 | 0.9914 | 0.9763 | 811 |
| poi | 0.6577 | 0.7674 | 0.7083 | 1277 |
| town | 0.9100 | 0.8071 | 0.8555 | 902 |
| assist | 0.0000 | 0.0000 | 0.0000 | 124 |
| cellno | 0.0000 | 0.0000 | 0.0000 | 123 |
| community | 0.0000 | 0.0000 | 0.0000 | 365 |

## 文件说明

- `train.py`: 模型训练脚本
- `model.py`: 模型定义（BiLSTM+CRF）
- `dataset.py`: 数据集处理类
- `predict.py`: 模型预测脚本
- `evaluate_dev.py`: 验证集评估脚本
- `best_model.pt`: 训练好的最佳模型权重
- `evaluate/dev_evaluation_report.txt`: 验证集评估报告
- `evaluate/dev_evaluation.png`: 验证集评估可视化图表
- `f1.png`: F1分数变化曲线图
- `loss.png`: 训练损失变化曲线图
- `队伍名_addr_parsing_run1.txt`: 预测结果提交文件

## 运行方式

### 安装依赖

```bash
pip install -r requirements.txt
```

### 训练模型

```bash
python train.py
```

### 预测验证集

```bash
python predict.py dev
```

### 预测测试集

```bash
python predict.py
```

### 评估验证集结果

```bash
python evaluate_dev.py
```

## 特色功能

1. **BiLSTM+CRF架构**: 结合双向LSTM的上下文信息和CRF的序列约束
2. **字符级分词**: 基于字符的分词方法，适用于中文地址解析
3. **自定义词表**: 在训练时动态构建字符级词表
4. **序列标注**: 使用BIOES标注体系进行细粒度地址要素识别
5. **可视化分析**: 提供训练过程的损失和F1分数变化曲线

## 技术栈

- **深度学习框架**: PyTorch
- **序列标注**: CRF (Conditional Random Field)
- **数据处理**: NumPy
- **可视化**: Matplotlib
- **评估指标**: seqeval