"""
Step B1-Part 1: 从零手写一个现代 Decoder-Only 混合语言模型（自然语言 + SID 推荐 Token）并跑通预训练
核心涵盖面试必考的 5 大预训练底座知识点：
1. 混合词表构建（自然语言 Token + <a_x><b_x><c_x> 推荐 SID Token）
2. 现代大模型三大标配组件：RMSNorm + Causal Multi-Head Attention + SwiGLU FFN
3. Pre-Norm 残差连接结构（x = x + sublayer(norm(x))，现代大模型防梯度消失标配）
4. 自回归预训练的核心秘密：输入与标签错位一位（inputs = ids[:, :-1], targets = ids[:, 1:]）
5. AdamW 优化器 + 梯度裁剪 + Perplexity（困惑度 PPL = exp(loss)）评估指标
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 1. 极简混合分词器（自然语言词 + SID 推荐码本词） ====================
class SimpleHybridTokenizer:
    def __init__(self):
        # 特殊符号：<pad>=0 补齐长度, <bos>=1 句子开头, <eos>=2 句子结尾
        self.tokens = ["<pad>", "<bos>", "<eos>"]
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2

    def build_vocab(self, corpus_texts):
        # 按空格切分收集所有出现过的自然语言词和 SID Token（如 <a_12>）
        for text in corpus_texts:
            for word in text.split():
                if word not in self.tokens:
                    self.tokens.append(word)
        self.str2id = {w: i for i, w in enumerate(self.tokens)}
        self.id2str = {i: w for i, w in enumerate(self.tokens)}

    @property
    def vocab_size(self):
        return len(self.tokens)

    def encode(self, text, max_len=24):
        ids = [self.bos_id] + [self.str2id[w] for w in text.split()] + [self.eos_id]
        # 截断或右侧补 <pad> 到统一长度，方便组成 Batch 矩阵
        ids = ids[:max_len]
        ids += [self.pad_id] * (max_len - len(ids))
        return ids

    def decode(self, ids):
        words = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx not in (self.pad_id, self.bos_id):
                words.append(self.id2str[idx])
        return " ".join(words)


# ==================== 2. 现代大模型组件 ①：RMSNorm ====================
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


# ==================== 3. 现代大模型组件 ②：因果多头自注意力 ====================
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        Q = self.W_q(x).reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        allowed = torch.ones(L, L, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))

        out = scores.softmax(dim=-1) @ V
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.W_o(out)


# ==================== 4. 现代大模型组件 ③：SwiGLU 前馈网络（LLaMA/Qwen/DeepSeek 标配） ====================
class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # 传统 FFN 只有 2 个矩阵；SwiGLU 有 3 个矩阵：门控 gate、上投影 up、下投影 down
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        # F.silu(z) = z * sigmoid(z)，也就是 Swish 激活函数；逐元素相乘起“门控开关”作用
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ==================== 5. 单层 Transformer Decoder Block（Pre-Norm 残差结构） ====================
class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x):
        # 【面试必考 Pre-Norm 残差结构】：先做 RMSNorm，再进子层，出来和原输入 x 相加（高速公路防梯度消失！）
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ==================== 6. 完整混合语言模型 MiniHybridLLM ====================
class MiniHybridLLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=2, d_ff=256, max_len=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)  # 可学习位置编码（让模型知道词的先后顺序）
        self.layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 【Weight Tying 权重共享】：词嵌入矩阵和输出预测头共享同一份权重，省参数且让输入输出空间对齐
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids):
        # input_ids: [B, L]
        B, L = input_ids.shape
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0)  # [1, L]
        x = self.tok_emb(input_ids) + self.pos_emb(positions)              # [B, L, D]

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)  # [B, L, vocab_size]：每个位置对全词表打分，预测“下一个词”
        return logits


# ==================== 7. 预训练主流程（Next-Token Prediction） ====================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"当前运行设备: {device}")

    # 构造迷你「自然语言 + SID 推荐码本」混合预训练语料
    # 注意看：里面既有商品 SID 与自然语言互译，也有用户行为序列，让模型同时学会两种语言！
    corpus = [
        "商品 <a_12> <b_45> <c_08> 是 兰蔻 抗老 保湿 精华 属于 护肤 品类",
        "商品 <a_12> <b_45> <c_19> 是 雅诗兰黛 修护 眼霜 属于 护肤 品类",
        "商品 <a_88> <b_03> <c_51> 是 美宝莲 丝绒 哑光 口红 属于 彩妆 品类",
        "兰蔻 抗老 保湿 精华 的 推荐编码 是 <a_12> <b_45> <c_08>",
        "雅诗兰黛 修护 眼霜 的 推荐编码 是 <a_12> <b_45> <c_19>",
        "美宝莲 丝绒 哑光 口红 的 推荐编码 是 <a_88> <b_03> <c_51>",
        "用户 历史 购买 <a_12> <b_45> <c_08> 偏好 抗老 护肤 推荐 下一件 <a_12> <b_45> <c_19>",
    ]

    tokenizer = SimpleHybridTokenizer()
    tokenizer.build_vocab(corpus)
    print(f"混合词表大小: {tokenizer.vocab_size}")

    # 把语料编码成整数张量: [Batch=7, SeqLen=18]
    batch_ids = torch.tensor([tokenizer.encode(t, max_len=18) for t in corpus], dtype=torch.long, device=device)

    model = MiniHybridLLM(vocab_size=tokenizer.vocab_size, d_model=128, num_heads=4, num_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    # 【核心！预训练自回归错位对齐】：
    # 输入给模型的是前 L-1 个词，对应的正确答案（标签）是往后错一位的后 L-1 个词！
    inputs = batch_ids[:, :-1]   # [B, L-1] 例如: [<bos>, 商品, <a_12>, <b_45>, ...]
    targets = batch_ids[:, 1:]   # [B, L-1] 例如: [商品, <a_12>, <b_45>, <c_08>, ...]

    for step in range(1, 151):
        logits = model(inputs)   # [B, L-1, vocab_size]
        # 计算交叉熵，ignore_index=0 表示遇到补齐用的 <pad> 自动跳过不算误差！
        loss = F.cross_entropy(
            logits.reshape(-1, tokenizer.vocab_size),
            targets.reshape(-1),
            ignore_index=tokenizer.pad_id,
        )

        optimizer.zero_grad()                     # 1. 清空上一步旧梯度
        loss.backward()                           # 2. 反向传播算当前梯度
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 3. 梯度裁剪防梯度爆炸
        optimizer.step()                          # 4. 更新模型权重

        if step % 30 == 0 or step == 1:
            ppl = math.exp(loss.item())           # 预训练核心评估指标：困惑度 Perplexity = e^Loss
            print(f"Step {step:3d} | Loss: {loss.item():.4f} | PPL(困惑度): {ppl:.2f}")

    # 测试预训练完的模型能不能自回归续写出正确的 SID 推荐编码！
    model.eval()
    prompt = "用户 历史 购买 <a_12> <b_45> <c_08> 偏好 抗老 护肤 推荐 下一件"
    cur_ids = [tokenizer.bos_id] + [tokenizer.str2id[w] for w in prompt.split()]
    inp = torch.tensor([cur_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(5):
            next_logits = model(inp)[:, -1, :]    # 只取最后一个位置的预测打分
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            inp = torch.cat([inp, next_id], dim=1)
            if next_id.item() == tokenizer.eos_id:
                break

    print("\n--- 预训练后续写测试 ---")
    print("输入前缀:", prompt)
    print("模型生成:", tokenizer.decode(inp[0].tolist()))


if __name__ == "__main__":
    main()
