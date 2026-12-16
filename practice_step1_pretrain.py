"""
🎯 动手闯关版 Step 1：亲手写通「自然语言 + SID 混合语言模型」预训练！

使用方法（拒绝无脑抄代码！）：
1. 不要看参考文件 step1_pretrain_from_scratch.py！
2. 本文件共有 4 个核心【TODO 关卡】（每关只需你自己动脑写 2~6 行代码）。
3. 每写完一关，直接运行 `python practice_step1_pretrain.py`，内置验收器会自动检查你的形状和逻辑：
   - 写对了会提示 ✅ 通关并解锁下一关；
   - 写错了会报出具体哪里不对，自己修好 Bug 的过程才是真正长脑子的时刻！
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 已为你搭好的脚手架：分词器与因果注意力（昨天你已亲手盲敲过！） ====================
class SimpleHybridTokenizer:
    def __init__(self):
        self.tokens = ["<pad>", "<bos>", "<eos>"]
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2

    def build_vocab(self, corpus_texts):
        for text in corpus_texts:
            for word in text.split():
                if word not in self.tokens:
                    self.tokens.append(word)
        self.str2id = {w: i for i, w in enumerate(self.tokens)}
        self.id2str = {i: w for i, w in enumerate(self.tokens)}

    @property
    def vocab_size(self):
        return len(self.tokens)

    def encode(self, text, max_len=18):
        ids = [self.bos_id] + [self.str2id[w] for w in text.split()] + [self.eos_id]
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
        out = (scores.softmax(dim=-1) @ V).transpose(1, 2).reshape(B, L, D)
        return self.W_o(out)


# ==============================================================================
# 🏆 【关卡 1】手写现代大模型两大组件：RMSNorm 与 SwiGLUFFN（只需写两处 forward）
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        """
        输入 x: [B, L, D]
        目标公式: x / sqrt( mean(x^2, 最后一维且保持维度) + self.eps ) * self.weight
        输出形状: [B, L, D]
        """
        # TODO (关卡 1-A, 约 2 行代码): 按上面公式算出均方根 rms，并返回归一化后乘以 self.weight 的结果
        raise NotImplementedError("请先完成【关卡 1-A】：RMSNorm.forward")


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        """
        输入 x: [B, L, D]
        目标逻辑:
          1) 用 self.w_gate(x) 过激活函数 F.silu(...) 得到门控信号 [B, L, d_ff]
          2) 与 self.w_up(x) 逐元素相乘 (*)
          3) 最后过 self.w_down(...) 压回 [B, L, D] 返回
        """
        # TODO (关卡 1-B, 约 1~3 行代码): 实现 SwiGLU 前向传播
        raise NotImplementedError("请先完成【关卡 1-B】：SwiGLUFFN.forward")


# ==============================================================================
# 🏆 【关卡 2】手写 Pre-Norm 残差连接 DecoderBlock
# ==============================================================================
class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x):
        """
        输入 x: [B, L, D]
        目标逻辑（现代大模型的 Pre-Norm 残差高速公路！注意顺序千万别写成 Post-Norm）：
          第 1 步: x 先过 norm1，再进 attn，出来的结果加回原 x，更新 x
          第 2 步: x 先过 norm2，再进 ffn，出来的结果加回 x，返回最终的 x
        """
        # TODO (关卡 2, 约 2~3 行代码): 实现两段 Pre-Norm 残差连接
        raise NotImplementedError("请先完成【关卡 2】：DecoderBlock.forward")


class MiniHybridLLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=2, d_ff=256, max_len=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


# ==============================================================================
# 🏆 【关卡 3】手写自回归预训练的「错位切片」与「忽略 Pad 的交叉熵 Loss」
# ==============================================================================
def compute_pretrain_loss(model, batch_ids, vocab_size, pad_id):
    """
    输入 batch_ids: [B, L] (包含开头 <bos>、正文、结尾 <eos> 和末尾补齐的 <pad>)
    目标逻辑:
      1) 构造错位输入 inputs: 取每行除了最后 1 个词之外的所有词 -> [B, L-1]
      2) 构造错位标签 targets: 取每行除了第 1 个词之外的所有词 -> [B, L-1]
      3) 把 inputs 喂给 model 得到 logits -> [B, L-1, vocab_size]
      4) 调用 F.cross_entropy(预测二维矩阵, 标签一维向量, ignore_index=pad_id) 返回 loss
         提示: F.cross_entropy 要求第1个参数形状是 [总词数, vocab_size]，第2个参数是 [总词数]，用 .reshape 变形！
    """
    # TODO (关卡 3, 约 4~5 行代码): 完成错位切片与交叉熵 Loss 计算
    raise NotImplementedError("请先完成【关卡 3】：compute_pretrain_loss")


# ==============================================================================
# 🏆 【关卡 4】手写自回归贪心解码（让训好的模型一个字一个字吐出推荐 SID！）
# ==============================================================================
@torch.no_grad()
def greedy_generate(model, prompt_ids, max_new_tokens, eos_id):
    """
    输入 prompt_ids: [1, L_prompt] (当前已有的前缀词 ID 张量)
    目标逻辑:
      循环 max_new_tokens 次：
        1) 把当前序列喂给 model 得到 logits: [1, 当前长度, vocab_size]
        2) 只取最后一个时间步的打分 logits[:, -1, :] -> [1, vocab_size]
        3) 找出得分最大的词 ID: argmax(dim=-1, keepdim=True) -> [1, 1]
        4) 用 torch.cat 在序列长度维度 (dim=1) 拼到 prompt_ids 后面
        5) 如果刚生成的词 `.item() == eos_id`，提前 break 结束循环
      返回拼完后的完整序列 prompt_ids
    """
    # TODO (关卡 4, 约 6~8 行代码): 实现自回归逐词生成循环
    raise NotImplementedError("请先完成【关卡 4】：greedy_generate")


# ==================== 自动化闯关验收器（无需修改，直接运行本文件即可检测！） ====================
def run_checkpoints():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 启动闯关验收 (设备: {device}) ...\n")

    # 验收关卡 1
    norm = RMSNorm(16).to(device)
    ffn = SwiGLUFFN(16, 32).to(device)
    dummy = torch.randn(2, 5, 16, device=device)
    out_norm = norm(dummy)
    out_ffn = ffn(dummy)
    assert out_norm.shape == (2, 5, 16), f"RMSNorm 输出形状不对: {out_norm.shape}"
    assert torch.allclose(out_norm.pow(2).mean(dim=-1), torch.ones(2, 5, device=device), atol=1e-3), "RMSNorm 均方根归一化数值不对，请检查公式！"
    assert out_ffn.shape == (2, 5, 16), f"SwiGLUFFN 输出形状不对: {out_ffn.shape}"
    print("✅ 【关卡 1 通过！】RMSNorm 与 SwiGLU 前馈网络完全正确！")

    # 验收关卡 2
    block = DecoderBlock(16, 4, 32).to(device)
    out_block = block(dummy)
    assert out_block.shape == (2, 5, 16), f"DecoderBlock 输出形状不对: {out_block.shape}"
    print("✅ 【关卡 2 通过！】Pre-Norm 残差连接结构完全正确！")

    # 验收关卡 3 & 开始真实预训练
    corpus = [
        "商品 <a_12> <b_45> <c_08> 是 兰蔻 抗老 保湿 精华 属于 护肤 品类",
        "商品 <a_12> <b_45> <c_19> 是 雅诗兰黛 修护 眼霜 属于 护肤 品类",
        "商品 <a_88> <b_03> <c_51> 是 美宝莲 丝绒 哑光 口红 属于 彩妆 品类",
        "兰蔻 抗老 保湿 精华 的 推荐编码 是 <a_12> <b_45> <c_08>",
        "雅诗兰黛 修护 眼霜 的 推荐编码 是 <a_12> <b_45> <c_19>",
        "用户 历史 购买 <a_12> <b_45> <c_08> 偏好 抗老 护肤 推荐 下一件 <a_12> <b_45> <c_19>",
    ]
    tokenizer = SimpleHybridTokenizer()
    tokenizer.build_vocab(corpus)
    batch_ids = torch.tensor([tokenizer.encode(t, max_len=18) for t in corpus], dtype=torch.long, device=device)

    model = MiniHybridLLM(vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    for step in range(1, 151):
        loss = compute_pretrain_loss(model, batch_ids, tokenizer.vocab_size, tokenizer.pad_id)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"   训练中 Step {step:3d} | Loss: {loss.item():.4f} | PPL: {math.exp(loss.item()):.2f}")

    assert loss.item() < 0.2, f"训练后 Loss ({loss.item():.4f}) 没有正常下降，请检查 inputs 和 targets 是否正确错位 1 位！"
    print("✅ 【关卡 3 通过！】自回归错位预训练成功收敛！")

    # 验收关卡 4
    model.eval()
    prompt = "用户 历史 购买 <a_12> <b_45> <c_08> 偏好 抗老 护肤 推荐 下一件"
    inp = torch.tensor([[tokenizer.bos_id] + [tokenizer.str2id[w] for w in prompt.split()]], dtype=torch.long, device=device)
    gen_ids = greedy_generate(model, inp, max_new_tokens=5, eos_id=tokenizer.eos_id)
    result_text = tokenizer.decode(gen_ids[0].tolist())
    print("\n🎉 【关卡 4 通过！全部通关！】")
    print("   输入前缀:", prompt)
    print("   模型续写:", result_text)


if __name__ == "__main__":
    run_checkpoints()
