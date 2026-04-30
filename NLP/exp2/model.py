import torch
import torch.nn as nn
from torchcrf import CRF

class AddressModel(nn.Module):
    def __init__(self, vocab_size, num_tags, embed_dim=128, lstm_hidden=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            bidirectional=True,
            batch_first=True
        )
        self.hidden2tag = nn.Linear(lstm_hidden * 2, num_tags)
        self.crf = CRF(num_tags, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        emb = self.embedding(input_ids)
        lstm_out, _ = self.bilstm(emb)
        emissions = self.hidden2tag(lstm_out)
        
        # 确保 attention_mask 是正确的类型和形状
        mask = attention_mask.bool() if attention_mask.dtype != torch.bool else attention_mask

        if labels is not None:
            # CRF 的 loss 计算
            loss = -self.crf(emissions, labels, mask=mask, reduction='mean')
            return loss
        else:
            # 解码
            return self.crf.decode(emissions, mask=mask)