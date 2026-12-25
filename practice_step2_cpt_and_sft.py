"""
🎯 动手闯关版 Step 2：词表扩充 (SID 融合) + 增量预训练 (CPT) + LoRA 有监督微调 (SFT) + 采样解码！

本文件带你亲手跑通工业界「自然语言大模型 → 混合生成式推荐大模型」的核心后训练流水线：
- 🏆 关卡 1：词表扩充 & 新 SID Token 均值初始化（对应字节头条 JD：推荐 Token + 自然语言 Token 融合）
- 🏆 关卡 2：手写 LoRALinear 层并冻结底座权重（验证初始化第 0 步 ΔW = BA = 0！）
- 🏆 关卡 3：构造 SFT 专属的 Prompt Loss Masking（labels=-100 只对 CoT 回答与推荐 SID 算 Loss！）
- 🏆 关卡 4：手写 Temperature + Top-K 随机采样（为 Step 3 的 GRPO 一次采样多个候选打地基！）

运行方式（每填完一关就运行一次自动验收集！）：
    python practice_step2_cpt_and_sft.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用 Step 1 的现代 Decoder-Only 底座组件（确保与 step1_pretrain_from_scratch.py 在同一目录）
from step1_pretrain_from_scratch import RMSNorm, CausalSelfAttention, SwiGLUFFN, DecoderBlock, MiniHybridLLM


# ==================== 脚手架：支持动态追加 SID 新词表的分词器 ====================
class ExpandableTokenizer:
    def __init__(self, base_words):
        self.tokens = ["<pad>", "<bos>", "<eos>"]
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2
        self._rebuild_maps()
        self.add_tokens(base_words)

    def _rebuild_maps(self):
        self.str2id = {w: i for i, w in enumerate(self.tokens)}
        self.id2str = {i: w for i, w in enumerate(self.tokens)}

    def add_tokens(self, new_words):
        added = 0
        for w in new_words:
            if w not in self.str2id:
                self.tokens.append(w)
                added += 1
        self._rebuild_maps()
        return added

    @property
    def vocab_size(self):
        return len(self.tokens)

    def encode_raw(self, text):
        return [self.str2id[w] for w in text.split()]

    def encode_padded(self, ids, max_len):
        ids = ids[:max_len]
        return ids + [self.pad_id] * (max_len - len(ids))

    def decode(self, ids):
        words = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx not in (self.pad_id, self.bos_id):
                words.append(self.id2str[idx])
        return " ".join(words)


# ==============================================================================
# 🏆 【关卡 1】词表扩充 & 新 SID Token 均值初始化
# ==============================================================================
def expand_vocab_with_mean_init(model, num_new_tokens):
    """
    背景：底座 model 原先只有自然语言词表（大小 old_V），现在新增了 num_new_tokens 个 SID 推荐词！
    如果把新增词随机初始化（std=1.0），数值分布和老词差太远，一开训就会梯度爆炸、冲坏底座语言能力。
    工业界标准做法（HuggingFace resize_token_embeddings 核心原理）：
      1) 拿到旧词嵌入权重 old_weight = model.tok_emb.weight.data，形状 [old_V, D]
      2) 算出新词表大小 new_V = old_V + num_new_tokens，新建 new_emb = nn.Embedding(new_V, D, device=old_weight.device)
      3) 在 with torch.no_grad(): 里：
           a) 把旧权重原封不动拷进新表前 old_V 行: new_emb.weight[:old_V] = old_weight
           b) 算出旧权重的均值向量 mean_vec = old_weight.mean(dim=0, keepdim=True)  # 形状 [1, D]
           c) 用 mean_vec 填满新表后 num_new_tokens 行: new_emb.weight[old_V:] = mean_vec
      4) 把 model.tok_emb 换成 new_emb，同时新建 model.lm_head = nn.Linear(D, new_V, bias=False).to(old_weight.device)
         并重新做权重共享: model.lm_head.weight = model.tok_emb.weight
      5) 返回 model
    """
    # TODO (关卡 1, 约 9~11 行代码): 实现词表扩容 + 旧权重拷贝 + 新词均值初始化 + 重新绑定 lm_head
    raise NotImplementedError("请先完成【关卡 1】：expand_vocab_with_mean_init")


# ==============================================================================
# 🏆 【关卡 2】手写 LoRALinear 低秩微调层（面试最高频手撕之一！）
# ==============================================================================
class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r=4, alpha=8):
        """
        传入一个已经预训练好的 base_linear (形状 [out_features, in_features])：
        目标逻辑:
          1) 保存 self.base = base_linear，并【冻结】原权重: self.base.weight.requires_grad = False
             (如果 self.base.bias is not None，也把 bias.requires_grad 设为 False)
          2) 拿到维度 out_f, in_f = base_linear.weight.shape 和设备 dev = base_linear.weight.device
          3) 创建两个可学习低秩矩阵（用 nn.Parameter，放到同一设备 dev 上）：
               - self.lora_A: 形状 [r, in_f]，用小高斯噪声初始化: torch.randn(r, in_f, device=dev) * 0.02
               - self.lora_B: 形状 [out_f, r]，【必须全 0 初始化】: torch.zeros(out_f, r, device=dev)
          4) 保存缩放系数 self.scaling = alpha / r
        """
        super().__init__()
        # TODO (关卡 2-A, 约 7~8 行代码): 冻结原权重并初始化 lora_A、lora_B 和 scaling
        raise NotImplementedError("请先完成【关卡 2-A】：LoRALinear.__init__")

    def forward(self, x):
        """
        输入 x: [B, L, in_f]
        目标公式: self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        输出形状: [B, L, out_f]
        """
        # TODO (关卡 2-B, 约 1~2 行代码): 计算原输出加上低秩增量
        raise NotImplementedError("请先完成【关卡 2-B】：LoRALinear.forward")


def inject_lora_and_freeze_backbone(model, r=4, alpha=8):
    """脚手架：冻结底座参数，给所有注意力层的 W_q 和 W_v 挂上你写的 LoRALinear，并保持词嵌入可微调新 SID"""
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.layers:
        layer.attn.W_q = LoRALinear(layer.attn.W_q, r=r, alpha=alpha)
        layer.attn.W_v = LoRALinear(layer.attn.W_v, r=r, alpha=alpha)
    # 新增的 SID Token 需要学习表征，因此解冻 tok_emb（由于权重共享，lm_head 也会同步更新）
    model.tok_emb.weight.requires_grad = True
    return model


# ==============================================================================
# 🏆 【关卡 3】SFT 的核心秘密：Prompt Loss Masking（把提问和 Pad 全标成 -100！）
# ==============================================================================
def build_sft_labels(input_ids, prompt_lens, pad_id):
    """
    输入:
      input_ids:   [B, L]  每一行是: [<bos>, ...用户提问Prompt..., ...模型回答CoT+SID..., <eos>, <pad>, <pad>]
      prompt_lens: 长度为 B 的普通 Python 列表，prompt_lens[i] 表示第 i 条样本里“<bos> + 用户提问”一共占了多少个词
      pad_id:      补齐空格的 ID (0)
    目标逻辑（超级核心！理解它就彻底懂了预训练和 SFT 的本质区别）：
      1) 先复制一份标签: labels = input_ids.clone()
      2) 对第 i 条样本 (i 从 0 到 B-1)，把前 prompt_lens[i] 个位置（即提问部分）全设成 -100：
           labels[i, :prompt_lens[i]] = -100
      3) 把整个 labels 里等于 pad_id 的补齐位置也全部设成 -100：
           labels[labels == pad_id] = -100
      4) 返回 labels
    """
    # TODO (关卡 3-A, 约 5 行代码): 构造屏蔽 Prompt 和 Pad 的 SFT 标签
    raise NotImplementedError("请先完成【关卡 3-A】：build_sft_labels")


def compute_sft_loss(model, input_ids, labels, vocab_size):
    """
    输入:
      input_ids: [B, L]
      labels:    [B, L] (Prompt 和 Pad 位置已经是 -100，只有回答部分是真实词 ID！)
    目标逻辑（对比 Step 1 预训练：同样错位 1 位，只是 ignore_index 换成 -100！）：
      1) 错位切片: inputs = input_ids[:, :-1], shift_labels = labels[:, 1:]
      2) 前向算 logits = model(inputs) -> [B, L-1, vocab_size]
      3) 调用 F.cross_entropy(logits.reshape(-1, vocab_size), shift_labels.reshape(-1), ignore_index=-100) 返回 loss
    """
    # TODO (关卡 3-B, 约 4 行代码): 错位计算 SFT 交叉熵 Loss
    raise NotImplementedError("请先完成【关卡 3-B】：compute_sft_loss")


# ==============================================================================
# 🏆 【关卡 4】Temperature + Top-K 随机采样（为 Step 3 GRPO 一次采样多个候选铺路！）
# ==============================================================================
def sample_next_token(last_logits, temperature=1.0, top_k=5):
    """
    输入 last_logits: [B, vocab_size] (模型最后一步对全词表的原始打分)
    目标逻辑:
      1) 温度缩放: scaled = last_logits / temperature
         (temperature < 1 会放大高分低分差距使输出更保守；> 1 更平缓多样)
      2) Top-K 截断（只留得分最高的前 top_k 个词，其余词置为 -inf 彻底屏蔽）：
           a) k = min(top_k, scaled.size(-1))
           b) 找出每行第 k 大的门槛值:
              top_vals, _ = torch.topk(scaled, k, dim=-1)   # [B, k]，已按从大到小排好
              min_keep = top_vals[:, -1:]                   # [B, 1]，第 k 名的门槛分！
           c) 凡是分数 < min_keep 的位置全填成 float("-inf"):
              filtered = scaled.masked_fill(scaled < min_keep, float("-inf"))
      3) 转概率: probs = filtered.softmax(dim=-1)
      4) 按概率随机抽 1 个词: next_id = torch.multinomial(probs, num_samples=1)  # 形状 [B, 1]
      5) 返回 next_id
    """
    # TODO (关卡 4, 约 7~8 行代码): 实现温度缩放 + Top-K 截断 + 多项式随机采样
    raise NotImplementedError("请先完成【关卡 4】：sample_next_token")


# ==================== 自动化闯关验收器（完整跑通：自然语言底座 → 扩词表 → CPT对齐 → LoRA SFT → 采样生成！） ====================
def run_checkpoints():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 启动 Step 2 闯关验收 (设备: {device}) ...\n")

    # 准备一个已经略懂自然语言的底座模型（用 std=0.02 规范初始化！）
    base_words = [
        "商品", "是", "兰蔻", "抗老", "保湿", "精华", "属于", "护肤", "品类",
        "雅诗兰黛", "修护", "眼霜", "美宝莲", "丝绒", "口红", "彩妆",
        "的", "编码", "用户", "买过", "要求", "不要", "想要", "回答:",
        "思维链", "排除", "偏好", "推荐", "清爽", "洁面", "洗面奶",
    ]
    tokenizer = ExpandableTokenizer(base_words)
    old_vocab_size = tokenizer.vocab_size

    model = MiniHybridLLM(vocab_size=old_vocab_size, d_model=128, num_heads=4, num_layers=2).to(device)
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # ---------- 验收关卡 1：词表扩充 + 均值初始化 ----------
    sid_tokens = ["<a_12>", "<b_45>", "<c_08>", "<c_19>", "<c_33>", "<a_88>", "<b_03>", "<c_51>"]
    num_new = tokenizer.add_tokens(sid_tokens)
    old_emb_snapshot = model.tok_emb.weight.data.clone()
    expected_mean = old_emb_snapshot.mean(dim=0, keepdim=True)

    model = expand_vocab_with_mean_init(model, num_new)
    assert model.tok_emb.weight.shape == (old_vocab_size + num_new, 128), "新 tok_emb 形状不对！"
    assert model.lm_head.weight.shape == (old_vocab_size + num_new, 128), "新 lm_head 形状不对！"
    assert model.lm_head.weight is model.tok_emb.weight, "别忘了重新把 lm_head.weight 绑定共享到 tok_emb.weight！"
    assert torch.allclose(model.tok_emb.weight[:old_vocab_size], old_emb_snapshot), "老词权重没有原封不动拷贝过去！"
    assert torch.allclose(model.tok_emb.weight[old_vocab_size:], expected_mean.expand(num_new, -1), atol=1e-5), "新词没有用老词均值初始化！"
    print(f"✅ 【关卡 1 通过！】词表从 {old_vocab_size} 安全扩容到 {tokenizer.vocab_size}（新增 {num_new} 个 SID Token）！")

    # ---------- 验收关卡 2：手写 LoRALinear ----------
    test_linear = nn.Linear(16, 32, bias=False).to(device)
    test_x = torch.randn(2, 5, 16, device=device)
    base_out = test_linear(test_x).detach()
    lora_layer = LoRALinear(test_linear, r=4, alpha=8)
    assert not lora_layer.base.weight.requires_grad, "原权重 base.weight 必须冻结 (requires_grad=False)！"
    assert lora_layer.lora_A.requires_grad and lora_layer.lora_B.requires_grad, "lora_A 和 lora_B 必须可训练！"
    assert torch.allclose(lora_layer(test_x), base_out, atol=1e-6), "初始化第 0 步 LoRA 输出必须严格等于原输出（检查 lora_B 是否全 0 初始化！）"
    print("✅ 【关卡 2 通过！】LoRALinear 冻结、全 0 初始化与前向增量完全正确！")

    # ---------- 阶段 1 (CPT 增量对齐) + 验收关卡 3 (LoRA SFT + Prompt Loss Masking) ----------
    # 先验证 build_sft_labels 逻辑是否严丝合缝
    sample_ids = torch.tensor([[1, 5, 6, 7, 8, 2, 0, 0]], device=device)
    sample_labels = build_sft_labels(sample_ids, prompt_lens=[3], pad_id=0)
    expected_labels = torch.tensor([[-100, -100, -100, 7, 8, 2, -100, -100]], device=device)
    assert torch.equal(sample_labels, expected_labels), f"SFT 标签掩码不对！期望 {expected_labels.tolist()}，实际 {sample_labels.tolist()}"

    # 1) 简短跑 80 步 CPT（全句算 Loss，让新 SID 词向量和商品中文语义对齐）
    cpt_texts = [
        "商品 <a_12> <b_45> <c_08> 是 兰蔻 抗老 保湿 精华 属于 护肤 品类",
        "商品 <a_12> <b_45> <c_19> 是 雅诗兰黛 修护 眼霜 属于 护肤 品类",
        "商品 <a_12> <b_45> <c_33> 是 兰蔻 清爽 洁面 洗面奶 属于 护肤 品类",
        "商品 <a_88> <b_03> <c_51> 是 美宝莲 丝绒 口红 属于 彩妆 品类",
    ]
    cpt_batch = torch.tensor(
        [tokenizer.encode_padded([tokenizer.bos_id] + tokenizer.encode_raw(t) + [tokenizer.eos_id], 18) for t in cpt_texts],
        dtype=torch.long, device=device,
    )
    opt_cpt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(80):
        logits = model(cpt_batch[:, :-1])
        loss_cpt = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), cpt_batch[:, 1:].reshape(-1), ignore_index=0)
        opt_cpt.zero_grad()
        loss_cpt.backward()
        opt_cpt.step()
    print(f"   [阶段 1 CPT 语义对齐完成] 最终 CPT Loss: {loss_cpt.item():.4f}")

    # 2) 挂载你写的 LoRA，开始阶段 2 SFT（CoT 推理 + Dislike 负向指令遵循！）
    model = inject_lora_and_freeze_backbone(model, r=4, alpha=8)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"   [LoRA 注入完成] 仅训练 {trainable:,} / {total:,} 参数 ({100 * trainable / total:.1f}%)")

    sft_pairs = [
        # (用户 Prompt 含正负向指令,  模型期望回答 含 CoT 推理与目标 SID)
        (
            "用户 买过 <a_12> <b_45> <c_08> 要求 不要 彩妆 回答:",
            "思维链 排除 彩妆 偏好 抗老 护肤 推荐 <a_12> <b_45> <c_19>",
        ),
        (
            "用户 买过 <a_12> <b_45> <c_19> 要求 想要 彩妆 回答:",
            "思维链 偏好 彩妆 口红 推荐 <a_88> <b_03> <c_51>",
        ),
        (
            "用户 买过 <a_88> <b_03> <c_51> 要求 不要 彩妆 想要 清爽 护肤 回答:",
            "思维链 排除 彩妆 偏好 清爽 护肤 推荐 <a_12> <b_45> <c_33>",
        ),
    ]
    sft_ids_list, prompt_lens = [], []
    for prompt_txt, resp_txt in sft_pairs:
        p_ids = [tokenizer.bos_id] + tokenizer.encode_raw(prompt_txt)
        r_ids = tokenizer.encode_raw(resp_txt) + [tokenizer.eos_id]
        prompt_lens.append(len(p_ids))
        sft_ids_list.append(tokenizer.encode_padded(p_ids + r_ids, max_len=28))

    sft_batch = torch.tensor(sft_ids_list, dtype=torch.long, device=device)
    sft_labels = build_sft_labels(sft_batch, prompt_lens, pad_id=tokenizer.pad_id)

    opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    for step in range(1, 151):
        loss_sft = compute_sft_loss(model, sft_batch, sft_labels, tokenizer.vocab_size)
        opt_sft.zero_grad()
        loss_sft.backward()
        opt_sft.step()
        if step == 1 or step % 50 == 0:
            print(f"   [阶段 2 LoRA SFT] Step {step:3d} | SFT Loss: {loss_sft.item():.4f}")

    assert loss_sft.item() < 0.15, f"SFT Loss ({loss_sft.item():.4f}) 收敛不够，检查 compute_sft_loss！"
    print("✅ 【关卡 3 通过！】Prompt Loss Masking + LoRA 指令微调成功收敛！")

    # ---------- 验收关卡 4：Temperature + Top-K 采样生成 ----------
    # 校验 Top-K 截断严格性（top_k=1 必须等于 argmax）
    fake_logits = torch.tensor([[1.0, 10.0, 2.0, 3.0]], device=device)
    picked = sample_next_token(fake_logits, temperature=0.8, top_k=1)
    assert picked.shape == (1, 1) and picked.item() == 1, "top_k=1 时必须严格选出最高分下标 1！"

    model.eval()
    test_prompt = "用户 买过 <a_12> <b_45> <c_08> 要求 不要 彩妆 回答:"
    inp = torch.tensor([[tokenizer.bos_id] + tokenizer.encode_raw(test_prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(12):
            last_logits = model(inp)[:, -1, :]
            next_id = sample_next_token(last_logits, temperature=0.5, top_k=3)
            inp = torch.cat([inp, next_id], dim=1)
            if next_id.item() == tokenizer.eos_id:
                break

    print("\n🎉 【关卡 4 通过！Step 2 全部通关！】")
    print("   用户指令:", test_prompt)
    print("   模型 CoT+SID 回答:", tokenizer.decode(inp[0].tolist()))


if __name__ == "__main__":
    run_checkpoints()
