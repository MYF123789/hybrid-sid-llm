"""
真实项目 Step 3：在单张 12GB RTX 5070 上对 Qwen2.5-3B-Instruct 跑在线 GRPO 强化学习对齐！

核心工程亮点（直接对标字节大厂后训练架构）：
  1. 【单底座双 LoRA 极省显存架构】：只加载 1 份 4-bit Qwen2.5-3B 底座（~1.8 GB），在上面同时挂
     两份轻量 LoRA Adapter（"policy" 可训练策略 + "ref" 冻结的 SFT 参考模型），省掉整整一个 3B 参考模型显存！
  2. 【推荐业务可验证规则奖励（Verifiable Reward）】：
     - 遵守 CoT 思维链 + 合法 4 位 SID 格式：+0.3
     - 精准命中真实下一个商品 SID：+2.5（命中同大类 <a_c0>：+0.8；合法未购：+0.4）
     - 违背用户 Dislike 负向指令（推了 <a_dislike_c0>）：狠罚 -2.5！
     - 生成库里不存在的幻觉空号 / 格式崩溃：狠罚 -1.5！
  3. 【DeepSeek-R1 同款逐 Token 归一化 GRPO Loss】：PPO-Clip + 逐 Token 无偏非负 KL 惩罚，防训崩！

运行方式：
  1) 快速冒烟测试（8 步，约 2~3 分钟验证通路和显存）：
     export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
     python -u real_qwen_beauty/03_train_grpo_qwen.py \
         --sft_dir ./outputs/qwen3b_beauty_sft_smoke --smoke_test

  2) 正式 GRPO 对齐训练（配合完整 SFT 权重，建议用 nohup 后台跑）：
     nohup python -u real_qwen_beauty/03_train_grpo_qwen.py \
         --sft_dir ./outputs/qwen3b_beauty_sft \
         --save_dir ./outputs/qwen3b_beauty_grpo \
         --grpo_steps 120 > grpo_train.log 2>&1 &
"""

import argparse
import json
import os
import re
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training

SID_PATTERN = re.compile(r"<a_(\d+)><b_(\d+)><c_(\d+)><d_(\d+)>")


def load_jsonl(path, limit=None):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
            if limit and len(data) >= limit:
                break
    return data


def load_hybrid_dual_adapter_model(model_name, sft_dir, use_qlora=True):
    """加载 1 份基座 + 恢复 1,024 个新 SID 词向量 + 同时挂 policy(可训) 和 ref(冻结) 两份 LoRA！"""
    tokenizer = AutoTokenizer.from_pretrained(sft_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Decoder-Only 批量采样生成必须左填充！

    if use_qlora:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
        )
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

    # 恢复扩容词表与 Stage 1/2 训好的 1,024 个 SID 向量
    base.resize_token_embeddings(len(tokenizer))
    sid_payload = torch.load(os.path.join(sft_dir, "sid_embeddings.pt"), map_location="cpu", weights_only=True)
    old_v = sid_payload["old_vocab_size"]
    with torch.no_grad():
        in_w = base.get_input_embeddings().weight
        in_w[old_v:] = sid_payload["new_input_emb"].to(in_w.device, dtype=in_w.dtype)
        if not sid_payload.get("tied", True) and "new_output_emb" in sid_payload:
            out_w = base.get_output_embeddings().weight
            out_w[old_v:] = sid_payload["new_output_emb"].to(out_w.device, dtype=out_w.dtype)

    # 加载两份 LoRA 到同一张 4-bit 底座上：零额外 3B 底座显存！
    model = PeftModel.from_pretrained(base, sft_dir, adapter_name="policy", is_trainable=True)
    model.load_adapter(sft_dir, adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    print("✅ 单底座双 LoRA (policy + frozen ref) 加载完成！")
    model.print_trainable_parameters()
    return model, tokenizer, sid_payload


def compute_rec_verifiable_reward(gen_text, target_sid, target_c0, target_c1, dislike_c0, hist_sid_set, valid_sid_set):
    """
    【层级稠密可验证规则奖励（Dense Hierarchical Reward Shaping）】：
    彻底解决纯稀疏奖励导致 GRPO 组内方差为 0（跳过更新）的经典 RL 冷启动难题！
    """
    reward = 0.0
    if "Thought:" in gen_text:
        reward += 0.2

    matches = SID_PATTERN.findall(gen_text)
    if not matches:
        return reward - 1.5, False  # 连合法 4 位 SID 语法都没吐出来

    # 吐出了合法 4 位 SID 语法结构先给基础格式分
    reward += 0.5
    c0, c1, c2, c3 = map(int, matches[-1])
    pred_sid = f"<a_{c0}><b_{c1}><c_{c2}><d_{c3}>"
    violated = (c0 == dislike_c0)

    # 1) Dislike 负向指令严格判罚（无论是否库内精确匹配，先校验一级类目是否踩雷！）
    if violated:
        reward -= 2.5
        return float(reward), True
    else:
        reward += 0.5

    # 2) 层级语义命中奖励（粗类目 c0 -> 子类目 (c0,c1) -> 精确目标商品）
    if c0 == target_c0:
        reward += 0.8
        if c1 == target_c1:
            reward += 0.6

    # 3) 真实商品库合法性与精准命中奖励
    if pred_sid == target_sid:
        reward += 2.5
    elif pred_sid in valid_sid_set:
        reward += (-0.4 if pred_sid in hist_sid_set else 0.4)

    return float(reward), False


def get_per_token_logprobs(model, seq_ids, attention_mask, prompt_len, pad_id):
    """计算回答部分每个有效 Token 的 logP -> [G, L_resp] 以及布尔掩码 [G, L_resp]"""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=seq_ids[:, :-1], attention_mask=attention_mask[:, :-1]).logits
    # 只截取回答对应的那一段（从 prompt_len - 1 开始预测第 prompt_len 个词！）
    resp_logits = logits[:, prompt_len - 1:, :].float()
    resp_targets = seq_ids[:, prompt_len:]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    token_logp = log_probs.gather(dim=-1, index=resp_targets.unsqueeze(-1)).squeeze(-1)
    mask = (resp_targets != pad_id).float()
    return token_logp, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./beauty_hybrid_data")
    parser.add_argument("--sft_dir", type=str, default="./outputs/qwen3b_beauty_sft")
    parser.add_argument("--save_dir", type=str, default="./outputs/qwen3b_beauty_grpo")
    parser.add_argument("--use_qlora", action="store_true", default=True)
    parser.add_argument("--group_size", type=int, default=4, help="每条 Prompt 采样多少个候选做组内对比 (G)")
    parser.add_argument("--grpo_steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.grpo_steps = 8
        args.save_dir = args.save_dir + "_smoke"
        print("🧪 已开启 GRPO 冒烟模式 (--smoke_test)：跑 8 步验证双 Adapter 显存与奖励更新！")

    with open(os.path.join(args.data_dir, "catalog_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    valid_sid_set = set(meta["item2sid"].values())
    grpo_prompts = load_jsonl(os.path.join(args.data_dir, "grpo_prompts.jsonl"), limit=500 if args.smoke_test else 5000)

    model, tokenizer, sid_payload = load_hybrid_dual_adapter_model(args.model_name, args.sft_dir, use_qlora=args.use_qlora)

    import bitsandbytes as bnb
    policy_params = [p for n, p in model.named_parameters() if p.requires_grad and "policy" in n]
    optimizer = bnb.optim.PagedAdamW8bit(policy_params, lr=args.lr, weight_decay=0.0)

    t0 = time.time()
    total_rewards, total_violations, skipped = [], [], 0
    print(f"\n🔥 开始真实 3B 在线【Stage 3 GRPO】总步数={args.grpo_steps}, Group G={args.group_size}, lr={args.lr}")

    for step in range(1, args.grpo_steps + 1):
        rec = grpo_prompts[(step - 1) % len(grpo_prompts)]
        prompt_text = rec["prompt"] + "\n"
        hist_set = set(rec["hist_sids"])

        # 1) 在线并行采样 G 条候选回答（开启 KV Cache 加速 Rollout！）
        model.set_adapter("policy")
        model.eval()
        model.config.use_cache = True
        p_enc = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        prompt_len = p_enc["input_ids"].shape[1]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rollouts = model.generate(
                input_ids=p_enc["input_ids"].repeat(args.group_size, 1),
                attention_mask=p_enc["attention_mask"].repeat(args.group_size, 1),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # 2) 用推荐业务层级稠密奖励函数逐条打分，并算 GRPO 组内相对优势！
        t_match = SID_PATTERN.findall(rec["target_sid"])
        target_c1 = int(t_match[0][1]) if t_match else -1
        r_list, v_list, sample_txt = [], [], ""
        for g in range(args.group_size):
            gen_txt = tokenizer.decode(rollouts[g, prompt_len:], skip_special_tokens=True)
            if g == 0:
                sample_txt = gen_txt
            rew, vio = compute_rec_verifiable_reward(
                gen_txt, rec["target_sid"], rec["target_c0"], target_c1, rec["dislike_c0"], hist_set, valid_sid_set
            )
            r_list.append(rew)
            v_list.append(int(vio))
        if step == 1 or step == args.grpo_steps:
            print(f"   [样本生成预览 Step {step}] 目标={rec['target_sid']} 禁用=<a_{rec['dislike_c0']}>\n   >>> {sample_txt.strip()}")

        rewards = torch.tensor(r_list, dtype=torch.float32, device=model.device)
        total_rewards.append(rewards.mean().item())
        total_violations.append(sum(v_list) / len(v_list))

        if rewards.std(unbiased=False) < 1e-5:
            skipped += 1
            if step == 1 or step % max(1, args.grpo_steps // 8) == 0:
                print(f"   [GRPO] Step {step:3d}/{args.grpo_steps} | 组内得分一致跳过更新 | 组均奖={rewards.mean().item():+.2f}")
            continue

        advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)  # [G]
        attn_mask = (rollouts != tokenizer.pad_token_id).long()

        # 3) 计算 old_logp 和冻结 ref_logp（切换到 "ref" adapter，零额外 3B 底座显存！）
        model.config.use_cache = False
        with torch.no_grad():
            model.set_adapter("policy")
            old_tok_logp, resp_mask = get_per_token_logprobs(model, rollouts, attn_mask, prompt_len, tokenizer.pad_token_id)
            model.set_adapter("ref")
            ref_tok_logp, _ = get_per_token_logprobs(model, rollouts, attn_mask, prompt_len, tokenizer.pad_token_id)

        # 4) 切回 "policy" 训练模式，算逐 Token GRPO Loss (PPO-Clip + Schulman 非负 KL) 并更新！
        model.set_adapter("policy")
        model.train()
        pol_tok_logp, _ = get_per_token_logprobs(model, rollouts, attn_mask, prompt_len, tokenizer.pad_token_id)

        ratio = torch.exp(pol_tok_logp - old_tok_logp)  # [G, L_resp]
        adv_exp = advantages.unsqueeze(1)               # [G, 1]
        clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
        pg_tok = -torch.min(ratio * adv_exp, clipped * adv_exp)

        log_r_ref = torch.clamp(ref_tok_logp - pol_tok_logp, min=-10.0, max=10.0)
        kl_tok = torch.exp(log_r_ref) - log_r_ref - 1.0

        # 对有效回答 Token 求平均（避免长短回答梯度失衡！）
        denom = resp_mask.sum().clamp(min=1.0)
        loss = ((pg_tok + args.kl_beta * kl_tok) * resp_mask).sum() / denom

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_params, 1.0)
        optimizer.step()

        if step == 1 or step % max(1, args.grpo_steps // 8) == 0 or step == args.grpo_steps:
            recent_r = sum(total_rewards[-10:]) / len(total_rewards[-10:])
            recent_v = sum(total_violations[-10:]) / len(total_violations[-10:])
            mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"   [GRPO] Step {step:3d}/{args.grpo_steps} | Loss: {loss.item():+.4f} | "
                f"近10步均奖: {recent_r:+.2f} | 近10步Dislike违背率: {recent_v:.1%} | "
                f"峰值显存: {mem_gb:.2f} GB | 耗时: {time.time() - t0:.1f}s"
            )

    # 保存 GRPO 对齐后的 policy LoRA 与 SID 词向量（保持与 Stage 2 完全一致的目录结构，方便 Stage 4 统一评测！）
    os.makedirs(args.save_dir, exist_ok=True)
    model.set_adapter("policy")
    model.save_pretrained(args.save_dir, selected_adapters=["policy"], save_embedding_layers=False)
    # 把保存的子目录 policy/ 里的权重平铺一份到根目录方便直接 PeftModel.from_pretrained(save_dir)
    policy_sub = os.path.join(args.save_dir, "policy")
    if os.path.isdir(policy_sub):
        import shutil
        for fname in os.listdir(policy_sub):
            shutil.move(os.path.join(policy_sub, fname), os.path.join(args.save_dir, fname))
        os.rmdir(policy_sub)
    tokenizer.save_pretrained(args.save_dir)
    torch.save(sid_payload, os.path.join(args.save_dir, "sid_embeddings.pt"))
    print(f"\n🎉 GRPO 训练完成（跳过无差异步={skipped}），已保存至: {args.save_dir}")


if __name__ == "__main__":
    main()
