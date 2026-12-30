"""
真实项目 Step 1：把服务器上现成的 Amazon Beauty 数据（index_rqvae.json + inter.json）
构建成「自然语言 × SID 混合生成式推荐大模型」专用的 4 份数据集：
  1. cpt_corpus.jsonl   —— 阶段 1 增量预训练（SID 层级语义描述 + 共现关系 + 行为序列续写，实现模态对齐）
  2. sft_train.jsonl    —— 阶段 2 有监督微调（被动序列推荐 + CoT 推理推荐 + 强历史惯性 Dislike 负向指令推荐）
  3. grpo_prompts.jsonl —— 阶段 3 GRPO 在线强化学习 Prompt 池（专门攻克 Dislike 不生效！）
  4. eval_test.jsonl    —— 阶段 4 全量/抽样测试集（严格 Leave-One-Out，直接对标你之前的 SASRec 和 TIGER 指标！）

运行示例（在 RTX 5070 服务器上）：
    python real_qwen_beauty/01_prepare_beauty_data.py \
        --data_dir /home/yfmeng/projects/tiger-thirdparty-repro/data/Beauty \
        --out_dir  ./beauty_hybrid_data
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict


def item_to_sid_str(code_list):
    """把 [228, 220, 159, 91] 转成 4 个专属推荐 Token 字符串: '<a_228><b_220><c_159><d_91>'"""
    prefixes = ["a", "b", "c", "d"]
    return "".join(f"<{prefixes[i]}_{c}>" for i, c in enumerate(code_list))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/yfmeng/projects/tiger-thirdparty-repro/data/Beauty",
        help="包含 index_rqvae.json 和 inter.json 的目录",
    )
    parser.add_argument("--out_dir", type=str, default="./beauty_hybrid_data")
    parser.add_argument("--max_hist", type=int, default=15, help="历史序列最多保留最近多少件商品")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. 读取商品 RQ-VAE 4 位语义编码与用户交互序列
    with open(os.path.join(args.data_dir, "index_rqvae.json"), "r", encoding="utf-8") as f:
        raw_index = json.load(f)
    with open(os.path.join(args.data_dir, "inter.json"), "r", encoding="utf-8") as f:
        raw_inter = json.load(f)

    # 统一转成 int item_id -> (c0, c1, c2, c3) & sid_str
    item2codes = {int(k): tuple(v) for k, v in raw_index.items()}
    item2sid = {k: item_to_sid_str(v) for k, v in item2codes.items()}
    sid2item = {v: k for k, v in item2sid.items()}

    # 统计每个一级语义簇 c0 的热门度（用于构造困难 Dislike 负向约束）
    c0_pop = Counter()
    cooccur = defaultdict(Counter)
    for _, seq in raw_inter.items():
        # 严格只用训练段 seq[:-2] 统计共现和热门度，杜绝验证/测试泄露！
        train_seq = seq[:-2]
        for i, it in enumerate(train_seq):
            if it not in item2codes:
                continue
            c0_pop[item2codes[it][0]] += 1
            if i + 1 < len(train_seq) and train_seq[i + 1] in item2codes:
                cooccur[it][train_seq[i + 1]] += 1

    top_clusters = [c0 for c0, _ in c0_pop.most_common(30)]
    print(f"加载完成: 用户数={len(raw_inter):,}, 商品数={len(item2codes):,}, 唯一SID数={len(sid2item):,}")

    # 收集所有需要扩充进 Qwen 词表的 SID 新 Token（4层 x 256 = 1,024 个）
    all_sid_tokens = [f"<{p}_{i}>" for p in ["a", "b", "c", "d"] for i in range(256)]

    # ==================== 构建数据集 1：CPT 增量预训练对齐语料 ====================
    cpt_records = []
    # 1A) 全库 12,101 件商品的“层级语义结构 + 协同共现”描述（让新扩的 SID Token 和自然语言对齐！）
    for it, codes in item2codes.items():
        sid = item2sid[it]
        c0, c1, c2, c3 = codes
        top_next = [item2sid[nxt] for nxt, _ in cooccur[it].most_common(3)]
        co_txt = f" Users who bought it often also buy {' '.join(top_next)}." if top_next else ""
        text = (
            f"Product {sid} belongs to coarse beauty category <a_{c0}>, "
            f"subcategory <a_{c0}><b_{c1}>, fine group <a_{c0}><b_{c1}><c_{c2}>.{co_txt}"
        )
        cpt_records.append({"text": text})

    # 1B) 用户训练段纯行为序列续写（对齐协同过滤序列分布）
    for _, seq in raw_inter.items():
        train_seq = [it for it in seq[:-2] if it in item2sid][-args.max_hist:]
        if len(train_seq) >= 3:
            sids_seq = " ".join(item2sid[it] for it in train_seq)
            cpt_records.append({"text": f"Beauty user chronological purchase sequence: {sids_seq}"})

    rng.shuffle(cpt_records)

    # ==================== 构建数据集 2 & 3 & 4：SFT / GRPO / Test ====================
    sft_records = []
    grpo_prompts = []
    eval_test_records = []

    def pick_hard_dislike_cluster(hist_items, target_c0):
        """
        构造「困难负向 Dislike 簇」：
        优先挑用户自己历史买过的、但不同于目标商品的一级类目 c0（模拟“以前买过/点过，但现在明确点 Dislike”的强惯性难题！）；
        如果历史全是同类目，则从全站 Top-30 热门类目里随机挑一个 != target_c0 的类目。
        """
        hist_other_c0 = [item2codes[it][0] for it in hist_items if item2codes[it][0] != target_c0]
        if hist_other_c0:
            return rng.choice(hist_other_c0)
        candidates = [c for c in top_clusters if c != target_c0]
        return rng.choice(candidates)

    for uid, seq in raw_inter.items():
        valid_seq = [it for it in seq if it in item2sid]
        if len(valid_seq) < 3:
            continue

        # --- A. 训练集（严格只用 valid_seq[:-2]，采用滑动前缀构造多样训练样本） ---
        train_seq = valid_seq[:-2]
        # 为控制单卡 RTX 5070 训练时长，每个用户取最后 2 个预测切点（覆盖 ~4.4 万条高质量 SFT 样本！）
        start_idx = max(1, len(train_seq) - 2)
        for t in range(start_idx, len(train_seq)):
            hist = train_seq[max(0, t - args.max_hist):t]
            target = train_seq[t]
            hist_str = " ".join(item2sid[it] for it in hist)
            target_sid = item2sid[target]
            t_c0, t_c1 = item2codes[target][0], item2codes[target][1]

            # 任务类型 1 (50%)：标准被动序列推荐（直接预测下一个 SID，最大化对齐 TIGER Recall/NDCG！）
            if rng.random() < 0.50:
                prompt = (
                    f"User beauty purchase history: {hist_str}\n"
                    f"Predict the next item Semantic ID:"
                )
                response = target_sid
                sft_records.append({"task": "passive_rec", "prompt": prompt, "response": response})
            else:
                # 任务类型 2 (50%)：CoT 推理 + Dislike 负向指令遵循（紧扣字节头条 JD 第 2、3 点！）
                dislike_c0 = pick_hard_dislike_cluster(hist, t_c0)
                recent_c0s = list(dict.fromkeys(f"<a_{item2codes[it][0]}>" for it in hist[-3:]))
                prompt = (
                    f"User beauty purchase history: {hist_str}\n"
                    f"User negative instruction: Do NOT recommend any item from category <a_{dislike_c0}>.\n"
                    f"Reason briefly with CoT and recommend the next item:"
                )
                response = (
                    f"Thought: Recent preferences include {' '.join(recent_c0s)}. "
                    f"Strictly exclude disliked category <a_{dislike_c0}> and focus on category <a_{t_c0}> "
                    f"sub-cluster <a_{t_c0}><b_{t_c1}>.\n"
                    f"Recommendation: {target_sid}"
                )
                sft_records.append({"task": "cot_dislike_rec", "prompt": prompt, "response": response})

        # --- B. 验证集（valid_seq[:-2] -> valid_seq[-2]）作为 GRPO 在线强化学习 Prompt 池！ ---
        val_hist = valid_seq[:-2][-args.max_hist:]
        val_target = valid_seq[-2]
        val_t_c0 = item2codes[val_target][0]
        val_dislike_c0 = pick_hard_dislike_cluster(val_hist, val_t_c0)
        grpo_prompts.append({
            "uid": uid,
            "prompt": (
                f"User beauty purchase history: {' '.join(item2sid[it] for it in val_hist)}\n"
                f"User negative instruction: Do NOT recommend any item from category <a_{val_dislike_c0}>.\n"
                f"Reason briefly with CoT and recommend the next item:"
            ),
            "target_sid": item2sid[val_target],
            "target_c0": val_t_c0,
            "dislike_c0": val_dislike_c0,
            "hist_sids": [item2sid[it] for it in valid_seq[:-2]],
        })

        # --- C. 测试集（严格 Leave-One-Out：valid_seq[:-1] -> valid_seq[-1]，对标 TIGER！） ---
        test_hist = valid_seq[:-1][-args.max_hist:]
        test_target = valid_seq[-1]
        test_t_c0 = item2codes[test_target][0]
        test_dislike_c0 = pick_hard_dislike_cluster(test_hist, test_t_c0)
        eval_test_records.append({
            "uid": uid,
            "passive_prompt": (
                f"User beauty purchase history: {' '.join(item2sid[it] for it in test_hist)}\n"
                f"Predict the next item Semantic ID:"
            ),
            "dislike_prompt": (
                f"User beauty purchase history: {' '.join(item2sid[it] for it in test_hist)}\n"
                f"User negative instruction: Do NOT recommend any item from category <a_{test_dislike_c0}>.\n"
                f"Reason briefly with CoT and recommend the next item:"
            ),
            "target_item": test_target,
            "target_sid": item2sid[test_target],
            "target_c0": test_t_c0,
            "dislike_c0": test_dislike_c0,
            "hist_items": valid_seq[:-1],
            "hist_sids": [item2sid[it] for it in valid_seq[:-1]],
        })

    rng.shuffle(sft_records)
    rng.shuffle(grpo_prompts)

    def save_jsonl(path, records):
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    save_jsonl(os.path.join(args.out_dir, "cpt_corpus.jsonl"), cpt_records)
    save_jsonl(os.path.join(args.out_dir, "sft_train.jsonl"), sft_records)
    save_jsonl(os.path.join(args.out_dir, "grpo_prompts.jsonl"), grpo_prompts)
    save_jsonl(os.path.join(args.out_dir, "eval_test.jsonl"), eval_test_records)

    with open(os.path.join(args.out_dir, "catalog_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "sid_tokens": all_sid_tokens,
                "num_items": len(item2codes),
                "item2sid": {str(k): v for k, v in item2sid.items()},
                "item2codes": {str(k): list(v) for k, v in item2codes.items()},
            },
            f,
            ensure_ascii=False,
        )

    print(f"\n✅ 全部数据构建完成，已保存至 {args.out_dir}:")
    print(f"   1) cpt_corpus.jsonl   : {len(cpt_records):,} 条 (阶段1 模态对齐预训练)")
    print(f"   2) sft_train.jsonl    : {len(sft_records):,} 条 (阶段2 被动推荐 + CoT/Dislike SFT)")
    print(f"   3) grpo_prompts.jsonl : {len(grpo_prompts):,} 条 (阶段3 GRPO 在线强化学习)")
    print(f"   4) eval_test.jsonl    : {len(eval_test_records):,} 条 (阶段4 严格 Leave-One-Out 测试集)")
    print("\n--- SFT 样本预览 (CoT + Dislike) ---")
    for rec in sft_records:
        if rec["task"] == "cot_dislike_rec":
            print("[Prompt]\n" + rec["prompt"])
            print("[Response]\n" + rec["response"])
            break


if __name__ == "__main__":
    main()
