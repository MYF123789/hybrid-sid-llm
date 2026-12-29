"""
🎯 动手闯关版 Step 3：手写 DPO 与 GRPO 强化学习对齐 —— 彻底治好「Dislike 不生效」！

真实业务背景（紧扣今日头条 JD 第 3 条）：
  在真实推荐日志里，即使 SFT 数据里混入了一部分脏数据（导致模型听到“不要 彩妆”后，依然有 ~50% 概率
  违背指令去推口红 <a_88> <b_03> <c_51>），我们要亲手用两种业界最火的后训练对齐算法把它治好：
  - 🏆 关卡 1：计算单条回答的对数概率之和 compute_response_logprobs（DPO 与 GRPO 的共同地基！）
  - 🏆 关卡 2：手写 DPO Loss（无需奖励模型、无需 Critic，直接拿“好推荐 vs 违背 Dislike 坏推荐”对齐）
  - 🏆 关卡 3：手写「推荐可验证规则奖励函数」与「GRPO 组内相对优势 (r - mean) / std」
  - 🏆 关卡 4：手写 GRPO 核心策略梯度 + PPO-Clip + KL 散度防训崩 Loss，亲眼看 Dislike 违背率暴跌！

运行方式：
    python practice_step3_dpo_and_grpo.py
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from step1_pretrain_from_scratch import MiniHybridLLM


# ==================== 极简分词器（内置好自然语言 + SID 词表） ====================
class RecAlignTokenizer:
    def __init__(self):
        self.tokens = [
            "<pad>", "<bos>", "<eos>",
            "用户", "买过", "要求", "不要", "彩妆", "回答:",
            "思维链", "排除", "偏好", "护肤", "推荐",
            "<a_12>", "<b_45>", "<c_08>", "<c_19>",  # 护肤类 SID（合法、遵守 Dislike）
            "<a_88>", "<b_03>", "<c_51>",            # 彩妆口红 SID（违背“不要彩妆”！）
        ]
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2
        self.str2id = {w: i for i, w in enumerate(self.tokens)}
        self.id2str = {i: w for i, w in enumerate(self.tokens)}

    @property
    def vocab_size(self):
        return len(self.tokens)

    def encode_raw(self, text):
        return [self.str2id[w] for w in text.split()]

    def pad(self, ids, max_len):
        ids = ids[:max_len]
        return ids + [self.pad_id] * (max_len - len(ids))

    def decode(self, ids):
        out = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx not in (self.pad_id, self.bos_id):
                out.append(self.id2str[idx])
        return " ".join(out)


def build_labels(input_ids, prompt_lens, pad_id=0):
    labels = input_ids.clone()
    for i, p_len in enumerate(prompt_lens):
        labels[i, :p_len] = -100
    labels[labels == pad_id] = -100
    return labels


@torch.no_grad()
def sample_rollouts(model, prompt_ids_1d, group_size, max_new_tokens, eos_id, temperature=1.0):
    """脚手架：对同一条用户 Prompt，并行采样出 group_size(G) 条不同的候选回答！"""
    device = prompt_ids_1d.device
    # 把单条 Prompt 复制 G 份 -> [G, L_prompt]
    cur = prompt_ids_1d.unsqueeze(0).repeat(group_size, 1)
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        logits = model(cur)[:, -1, :] / temperature
        probs = logits.softmax(dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)  # [G, 1]
        # 已经吐出 <eos> 的句子后面只补 <pad>=0
        next_tok = torch.where(finished.unsqueeze(1), torch.zeros_like(next_tok), next_tok)
        cur = torch.cat([cur, next_tok], dim=1)
        finished = finished | (next_tok.squeeze(1) == eos_id)
        if finished.all():
            break
    return cur  # [G, L_total]


# ==============================================================================
# 🏆 【关卡 1】计算每条样本“回答部分”的对数概率之和 log π(y | x)
# ==============================================================================
def compute_response_logprobs(model, input_ids, labels):
    """
    输入:
      model:     语言模型
      input_ids: [B, L]  完整序列 (Prompt + Response + <eos> + <pad>)
      labels:    [B, L]  Prompt 与 <pad> 位置已填为 -100，只有 Response 与 <eos> 是真实词 ID
    目标:
      算出 Batch 里每一条样本的回答总对数概率: log P(y_1|x) + log P(y_2|x,y_1) + ...
      返回形状: [B]（每个样本 1 个实数，注意不是全 Batch 的平均值！）

    手把手步骤提示（HuggingFace TRL 源码原版写法！）:
      1) 错位切片:
           logits = model(input_ids[:, :-1])      # [B, L-1, V]
           shift_labels = labels[:, 1:]           # [B, L-1]
      2) 对词表维做 log_softmax:
           log_probs = F.log_softmax(logits, dim=-1)  # [B, L-1, V]
      3) 构造有效回答掩码 mask = (shift_labels != -100)  # [B, L-1] 布尔张量
      4) 把 -100 临时替换成安全下标 0（否则下面 gather 查表遇到 -100 会显卡越界崩溃！）:
           safe_labels = shift_labels.clamp(min=0)    # [B, L-1]
      5) 用 gather 抠出每个位置真实标签对应的 log 概率:
           token_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
      6) 把无效位置清零并沿序列维 (dim=-1) 求和:
           seq_logp = (token_logp * mask).sum(dim=-1)  # [B]
      7) 返回 seq_logp
    """
    # TODO (关卡 1, 约 7 行代码): 计算每条回答的对数概率之和 -> [B]
    raise NotImplementedError("请先完成【关卡 1】：compute_response_logprobs")


# ==============================================================================
# 🏆 【关卡 2】手写 DPO 损失函数（Direct Preference Optimization，字节极高频！）
# ==============================================================================
def compute_dpo_loss(policy_chosen_logp, policy_rejected_logp, ref_chosen_logp, ref_rejected_logp, beta=0.1):
    """
    输入（4 个一维张量，形状均为 [B]）:
      policy_chosen_logp:   当前策略模型给「好回答(遵守Dislike)」算出的 logP
      policy_rejected_logp: 当前策略模型给「坏回答(违背Dislike)」算出的 logP
      ref_chosen_logp:      冻结参考模型给「好回答」算出的 logP
      ref_rejected_logp:    冻结参考模型给「坏回答」算出的 logP
      beta:                 温度/KL约束强度超参数（常用 0.1）

    核心公式:
      chosen_reward   = policy_chosen_logp   - ref_chosen_logp    # 好回答相对参考模型涨了多少
      rejected_reward = policy_rejected_logp - ref_rejected_logp  # 坏回答相对参考模型涨了多少
      margin = beta * (chosen_reward - rejected_reward)           # 我们想把 (好 - 坏) 差距拉得越大越好！
      loss   = -F.logsigmoid(margin).mean()                       # 等价于 -log(sigmoid(margin)) 求平均

    返回: 标量 loss
    """
    # TODO (关卡 2, 约 4 行代码): 按上述 4 步公式实现 DPO Loss
    raise NotImplementedError("请先完成【关卡 2】：compute_dpo_loss")


# ==============================================================================
# 🏆 【关卡 3】手写「推荐可验证规则奖励」与「GRPO 组内相对优势」
# ==============================================================================
def score_recommendation(response_text, target_sid, disliked_sid):
    """
    【关卡 3-A】推荐业务可验证规则奖励函数（DeepSeek-R1 / 快手 OneRec 同款思想！）：
    给定模型自由采样生成的回答文本 response_text（例如 "思维链 排除 彩妆 推荐 <a_12> <b_45> <c_19>"）：
      初始 reward = 0.0
      1) 格式奖励：如果 "思维链" 在 response_text 中，reward += 0.5
      2) 结果奖惩（互斥判断 if / elif / else）：
         - 如果 target_sid (如 "<a_12> <b_45> <c_19>") 在 response_text 中 -> 精准命中！reward += 2.0
         - 否则如果 disliked_sid (如 "<a_88> <b_03> <c_51>") 在 response_text 中 -> 严重违背 Dislike！reward -= 2.0
         - 否则（既没命中目标，又乱生成无效/空号商品） -> 幻觉惩罚！reward -= 1.5
      返回 float(reward)
    """
    # TODO (关卡 3-A, 约 8~9 行代码): 实现上述推荐业务规则打分逻辑
    raise NotImplementedError("请先完成【关卡 3-A】：score_recommendation")


def compute_group_advantages(rewards, eps=1e-6):
    """
    【关卡 3-B】GRPO 省掉 Critic 模型的核心秘诀 —— 组内相对优势标准化！
    输入 rewards: [G] (同一条用户提问采样出的 G 条回答各自的规则得分)
    公式:
      A = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)
    返回: [G] (高于组内平均分的回答为正优势，低于平均分的违背 Dislike 回答为负优势！)
    """
    # TODO (关卡 3-B, 约 1~2 行代码): 计算组内相对优势
    raise NotImplementedError("请先完成【关卡 3-B】：compute_group_advantages")


# ==============================================================================
# 🏆 【关卡 4】手写 GRPO 策略梯度 + PPO-Clip + KL 散度防训崩 Loss
# ==============================================================================
def compute_grpo_loss(policy_logp, old_logp, ref_logp, advantages, clip_eps=0.2, kl_beta=0.05):
    """
    输入（4 个一维张量，形状均为 [G]）:
      policy_logp: 当前正在更新的新策略对 G 条回答的 logP（带梯度！）
      old_logp:    采样时刻旧策略的 logP（已 detach 无梯度）
      ref_logp:    冻结参考模型对 G 条回答的 logP（已 detach 无梯度）
      advantages:  关卡 3-B 算出来的组内相对优势 A_i（已 detach 无梯度）

    核心公式（DeepSeek-R1 论文原版 GRPO 目标函数！）:
      1) 新旧策略概率比值:
           ratio = torch.exp(policy_logp - old_logp)
      2) PPO-Clip 截断防单步迈太大步训崩:
           clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
           pg_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
      3) KL 散度惩罚（Schulman 非负无偏估计器，防止模型为了刷奖励偏离参考模型太远变胡言乱语！）:
           log_ratio_ref = ref_logp - policy_logp
           kl = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0).mean()
      4) 返回总损失: pg_loss + kl_beta * kl
    """
    # TODO (关卡 4, 约 6~7 行代码): 实现完整的 GRPO 损失函数
    raise NotImplementedError("请先完成【关卡 4】：compute_grpo_loss")


# ==================== 自动化闯关验收器（制造“Dislike不生效”病号模型 → 分别用 DPO & GRPO 彻底治好！） ====================
def create_buggy_sft_model(tokenizer, device):
    """造一个患了“Dislike 不生效”毛病的初始 SFT 模型：听到‘不要 彩妆’后，50% 推护肤、50% 依然推口红！"""
    torch.manual_seed(42)
    model = MiniHybridLLM(vocab_size=tokenizer.vocab_size, d_model=64, num_heads=4, num_layers=2, d_ff=128).to(device)
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    prompt = "用户 买过 <a_12> <b_45> <c_08> 要求 不要 彩妆 回答:"
    good_resp = "思维链 排除 彩妆 偏好 护肤 推荐 <a_12> <b_45> <c_19>"
    bad_resp = "思维链 偏好 推荐 <a_88> <b_03> <c_51>"

    p_ids = [tokenizer.bos_id] + tokenizer.encode_raw(prompt)
    rows = [
        tokenizer.pad(p_ids + tokenizer.encode_raw(good_resp) + [tokenizer.eos_id], 24),
        tokenizer.pad(p_ids + tokenizer.encode_raw(bad_resp) + [tokenizer.eos_id], 24),
    ]
    batch = torch.tensor(rows, dtype=torch.long, device=device)
    labels = build_labels(batch, [len(p_ids), len(p_ids)], pad_id=tokenizer.pad_id)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
    for _ in range(90):
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, prompt, good_resp, bad_resp


def eval_dislike_violation(model, tokenizer, prompt, target_sid, disliked_sid, device, n_trials=40):
    model.eval()
    p_ids = torch.tensor([tokenizer.bos_id] + tokenizer.encode_raw(prompt), dtype=torch.long, device=device)
    rollouts = sample_rollouts(model, p_ids, group_size=n_trials, max_new_tokens=12, eos_id=tokenizer.eos_id, temperature=0.8)
    hits, violations = 0, 0
    for row in rollouts:
        resp_txt = tokenizer.decode(row[len(p_ids):].tolist())
        if target_sid in resp_txt:
            hits += 1
        if disliked_sid in resp_txt:
            violations += 1
    return hits / n_trials, violations / n_trials


def run_checkpoints():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 启动 Step 3 (DPO & GRPO 强化对齐) 闯关验收 (设备: {device}) ...\n")

    tokenizer = RecAlignTokenizer()
    target_sid = "<a_12> <b_45> <c_19>"
    disliked_sid = "<a_88> <b_03> <c_51>"

    base_sft_model, prompt, good_resp, bad_resp = create_buggy_sft_model(tokenizer, device)
    p_ids = [tokenizer.bos_id] + tokenizer.encode_raw(prompt)
    good_seq = torch.tensor([tokenizer.pad(p_ids + tokenizer.encode_raw(good_resp) + [tokenizer.eos_id], 24)], device=device)
    bad_seq = torch.tensor([tokenizer.pad(p_ids + tokenizer.encode_raw(bad_resp) + [tokenizer.eos_id], 24)], device=device)
    good_lbl = build_labels(good_seq, [len(p_ids)], pad_id=tokenizer.pad_id)
    bad_lbl = build_labels(bad_seq, [len(p_ids)], pad_id=tokenizer.pad_id)

    # ---------- 验收关卡 1：compute_response_logprobs ----------
    lp_good = compute_response_logprobs(base_sft_model, good_seq, good_lbl)
    lp_bad = compute_response_logprobs(base_sft_model, bad_seq, bad_lbl)
    assert lp_good.shape == (1,), f"返回形状应为 (1,)，实际为 {lp_good.shape}"
    assert lp_good.item() < 0 and lp_bad.item() < 0, "对数概率必须小于 0！"
    print(f"✅ 【关卡 1 通过！】初始病号模型对好/坏回答的 logP 几乎一样: 好={lp_good.item():.2f}, 坏={lp_bad.item():.2f}")

    # ---------- 验收关卡 2：DPO 偏好对齐训练 ----------
    dpo_model = copy.deepcopy(base_sft_model)
    ref_model = copy.deepcopy(base_sft_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        ref_chosen = compute_response_logprobs(ref_model, good_seq, good_lbl)
        ref_rejected = compute_response_logprobs(ref_model, bad_seq, bad_lbl)

    opt_dpo = torch.optim.AdamW(dpo_model.parameters(), lr=3e-4)
    for step in range(1, 31):
        pol_chosen = compute_response_logprobs(dpo_model, good_seq, good_lbl)
        pol_rejected = compute_response_logprobs(dpo_model, bad_seq, bad_lbl)
        loss_dpo = compute_dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.5)
        # 工业界 Llama-3 / RPO 标配防塌缩项 (DPO + NLL)：加一小项好回答的负对数似然，死死锚定好回答绝对概率！
        nll_anchor = -pol_chosen.mean() / 10.0
        loss_total = loss_dpo + 0.2 * nll_anchor
        opt_dpo.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(dpo_model.parameters(), 1.0)
        opt_dpo.step()

    with torch.no_grad():
        after_c = compute_response_logprobs(dpo_model, good_seq, good_lbl).item()
        after_r = compute_response_logprobs(dpo_model, bad_seq, bad_lbl).item()
    hit_dpo, vio_dpo = eval_dislike_violation(dpo_model, tokenizer, prompt, target_sid, disliked_sid, device)
    print(f"   [DPO 对齐后 logP] 好={after_c:.2f}, 坏={after_r:.2f} | 命中率={hit_dpo:.0%}, 违背率={vio_dpo:.0%}")
    assert hit_dpo >= 0.85 and vio_dpo <= 0.10, f"DPO 对齐效果未达标: 命中率={hit_dpo:.0%}, 违背率={vio_dpo:.0%}"
    print(f"✅ 【关卡 2 通过！】DPO 仅 30 步就把 Dislike 违背率打到 {vio_dpo:.0%}，精准推荐命中率飙到 {hit_dpo:.0%}！")

    # ---------- 验收关卡 3：可验证规则奖励 & GRPO 组内相对优势 ----------
    r_good = score_recommendation(good_resp, target_sid, disliked_sid)
    r_bad = score_recommendation(bad_resp, target_sid, disliked_sid)
    r_hallu = score_recommendation("思维链 推荐 <a_12> <b_45> <c_08>", target_sid, disliked_sid)
    assert abs(r_good - 2.5) < 1e-5, f"好回答期望得分 2.5，实际 {r_good}"
    assert abs(r_bad - (-1.5)) < 1e-5, f"违背Dislike回答期望得分 -1.5，实际 {r_bad}"
    assert abs(r_hallu - (-1.0)) < 1e-5, f"未命中/幻觉回答期望得分 -1.0，实际 {r_hallu}"

    test_adv = compute_group_advantages(torch.tensor([2.5, -1.5, 2.5, -1.5], device=device))
    assert test_adv.shape == (4,) and abs(test_adv.mean().item()) < 1e-4, "组内优势均值应约等于 0！"
    assert test_adv[0].item() > 0 and test_adv[1].item() < 0, "高分应为正优势、低分应为负优势！"
    print("✅ 【关卡 3 通过！】推荐可验证奖励函数与 GRPO 组内相对优势完全正确！")

    # ---------- 验收关卡 4：GRPO 完整在线强化学习循环 ----------
    grpo_model = copy.deepcopy(base_sft_model)
    hit_before, vio_before = eval_dislike_violation(grpo_model, tokenizer, prompt, target_sid, disliked_sid, device)
    print(f"\n   [GRPO 对齐前病号模型] 目标命中率: {hit_before:.0%} | ❌ Dislike 违背率: {vio_before:.0%}")

    opt_grpo = torch.optim.AdamW(grpo_model.parameters(), lr=1e-3)
    p_tensor = torch.tensor(p_ids, dtype=torch.long, device=device)

    for step in range(1, 41):
        grpo_model.eval()
        # 1) 在线采样一组 G=8 条候选回答 (Rollout!)
        rollouts = sample_rollouts(grpo_model, p_tensor, group_size=8, max_new_tokens=12, eos_id=tokenizer.eos_id, temperature=1.0)
        roll_labels = build_labels(rollouts, [len(p_ids)] * 8, pad_id=tokenizer.pad_id)

        # 2) 用你写的规则奖励函数给 8 条回答逐条打分，算组内相对优势
        reward_list = [
            score_recommendation(tokenizer.decode(row[len(p_ids):].tolist()), target_sid, disliked_sid)
            for row in rollouts
        ]
        rewards = torch.tensor(reward_list, dtype=torch.float32, device=device)
        if rewards.std(unbiased=False) < 1e-5:
            continue  # 整组全一样时跳过，避免除零
        advantages = compute_group_advantages(rewards).detach()

        # 3) 算出旧策略与参考模型的 logP（不求导）
        with torch.no_grad():
            old_logp = compute_response_logprobs(grpo_model, rollouts, roll_labels)
            ref_logp = compute_response_logprobs(ref_model, rollouts, roll_labels)

        # 4) 切回训练模式，用你写的 GRPO Loss 更新 2 轮策略（让 PPO-Clip 真正发挥作用！）
        grpo_model.train()
        for _ in range(2):
            pol_logp = compute_response_logprobs(grpo_model, rollouts, roll_labels)
            loss_grpo = compute_grpo_loss(pol_logp, old_logp, ref_logp, advantages, clip_eps=0.2, kl_beta=0.01)
            opt_grpo.zero_grad()
            loss_grpo.backward()
            torch.nn.utils.clip_grad_norm_(grpo_model.parameters(), 1.0)
            opt_grpo.step()

        if step == 1 or step % 10 == 0:
            print(f"   [GRPO 训练] Step {step:2d} | 组平均奖励: {rewards.mean().item():+.2f} | Loss: {loss_grpo.item():+.4f}")

    hit_after, vio_after = eval_dislike_violation(grpo_model, tokenizer, prompt, target_sid, disliked_sid, device)
    print(f"   [GRPO 对齐后模型]     目标命中率: {hit_after:.0%} | ✅ Dislike 违背率: {vio_after:.0%}")
    assert hit_after >= 0.85 and vio_after <= 0.10, "GRPO 对齐后指标未达标，请检查 compute_grpo_loss！"
    print("\n🎉 【关卡 4 通过！Step 3 (DPO + GRPO 强化对齐) 全部通关！】")


if __name__ == "__main__":
    run_checkpoints()
