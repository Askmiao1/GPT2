import torch
import torch.nn as nn
from torch.nn.functional import softmax
import config

class MultiHeadAtttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        if d_out % num_heads != 0:
            print("错误")
            exit(0)

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # 用来组合各个注意力头的输出
        self.dropout = nn.Dropout(dropout)
        self.mask = torch.triu(torch.ones(context_length, context_length).to(config.device), diagonal=1)

    def forward(self, X):
        # number_token应该等于context_length
        b, number_tokens, d_in = X.shape
        # 下面的三个矩阵维度为 B, number_tokens, d_out
        keys = self.W_k(X)
        querys = self.W_q(X)
        values = self.W_v(X)
        # num_head * head_dim = d_out
        keys = keys.view(b, number_tokens, self.num_heads, self.head_dim)
        querys = querys.view(b, number_tokens, self.num_heads, self.head_dim)
        values = values.view(b, number_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        querys = querys.transpose(1, 2)
        values = values.transpose(1, 2)

        attention_score = querys @ keys.transpose(2, 3)
        # 取出对应的词元长度的矩阵
        mask_bool = self.mask.bool()[:number_tokens, :number_tokens]
        attention_score.masked_fill_(mask_bool, -torch.inf)
        attention_weight = softmax(attention_score / keys.shape[-1] ** 0.5, dim=-1)
        attention_weight = self.dropout(attention_weight)
        context_vec = (attention_weight @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, number_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec

if __name__ == '__main__':
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],  # Your     (x^1)
         [0.55, 0.87, 0.66],  # journey  (x^2)
         [0.57, 0.85, 0.64],  # starts   (x^3)
         [0.22, 0.58, 0.33],  # with     (x^4)
         [0.77, 0.25, 0.10],  # one      (x^5)
         [0.05, 0.80, 0.55]]  # step     (x^6)
    )
    heads = MultiHeadAtttention(d_in=3, d_out=2, context_length=10, dropout=0.1, num_heads=2)
    batch_input = inputs.unsqueeze(0)
    X = heads(batch_input)
    print(X.shape)