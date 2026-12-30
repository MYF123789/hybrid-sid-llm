"""
真实项目 Step 4：全功能评测脚本 —— 稀疏前缀计数约束解码 + KV Cache 加速对比 + Recall/NDCG & Dislike 违背率！

支持对任意 checkpoint（Stage 2 SFT 或 Stage 3 GRPO）一键跑出 3 组可直接写进简历的硬核实验数据：
  1) 【被动序列推荐（直接对标你服务器的 SASRec 和 TIGER Recall@10=5.57%）】：
     挂载你亲手设计的 SparsePrefixCountIndex 作为 HuggingFace LogitsProcessor，
     用 Beam Search=20 生成 Top-20，保证 0% 空号幻觉 + 0% 历史重复，计算 Recall@5/10/20 & NDCG@5/10/20！
  2) 【CoT + Dislike 负向指令遵循（对比 SFT vs GRPO）】：
     统计 Dislike 违背率（越低越好！）、合法商品率、CoT 思维链格式率与类目命中率！
  3) 【真实 36 层 Qwen2.5-3B 推理延迟对比】：
     实测 `use_cache=False`（关 KV Cache）vs `use_cache=True`（开 KV Cache）的真实加速比！

运行示例（先测 100 名用户 2 分钟出结果；最终简历跑 1000 或全量用户）：
    export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
    python -u real_qwen_beauty/04_eval_constrained_kv.py \
        --ckpt_dir ./outputs/qwen3b_beauty_sft_smoke \
        --num_eval 100 --num_beams 20
"""

import argparse
import json
import math
import os
import re
import time
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList
from peft import PeftModel

SID_PATTERN = re.compile(r"<a_(\d+)><b_(\d+)><c_(\d+)><d_(\d+)>")


class SparsePrefixCountIndex:
    """你亲手实现的稀疏前缀计数索引 —— 直接工作在 Qwen 的真实 Token ID 上！"""
    def __init__(self, all_item_token_tuples):
        self.global_counts = self._build(all_item_token_tuples)

    @staticmethod
    def _build(tuples_list):
        counts = defaultdict(lambda: defaultdict(int))
        for tup in tuples_list:
            for step in range(len(tup)):
                counts[tup[:step]][tup[step]] += 1
        return counts

    def build_user_hist(self, user_tuples):
        return self._build(user_tuples)

    def allowed_next(self, prefix, user_hist):
        cand = self.global_counts.get(prefix, {})
        hist = user_hist.get(prefix, {})
        return [tok for tok, cnt in cand.items() if cnt - hist.get(tok, 0) > 0]


class SparsePrefixLogitsProcessor(LogitsProcessor):
    """HuggingFace generate 专属稀疏前缀约束解码器（严格按 row // num_beams 杜绝跨用户错位！）"""
    def __init__(self, index_obj, user_hist_list, prompt_len, num_beams):
        self.index_obj = index_obj
        self.user_hist_list = user_hist_list
        self.prompt_len = prompt_len
        self.num_beams = num_beams

    def __call__(self, input_ids, scores):
        masked = torch.full_like(scores, float("-inf"))
        for row in range(scores.size(0)):
            u = row // self.num_beams
            prefix = tuple(input_ids[row, self.prompt_len:].tolist())
            allowed = self.index_obj.allowed_next(prefix, self.user_hist_list[u])
            if allowed:
                masked[row, allowed] = scores[row, allowed]
        return masked


def load_eval_model(model_name, ckpt_dir, use_4bit=False):
    """
    评测推理时默认用原生 BF16 加载 3B（权重仅 6.2 GB，比 4-bit 推理快 2 倍且无量化损失！）；
    如果显卡同时有其他程序占用显存紧张，可加 --use_4bit 压到 2.2 GB！
    """
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        base = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )

    base.resize_token_embeddings(len(tokenizer))
    sid_payload = torch.load(os.path.join(ckpt_dir, "sid_embeddings.pt"), map_location="cpu", weights_only=True)
    old_v = sid_payload["old_vocab_size"]
    with torch.no_grad():
        in_w = base.get_input_embeddings().weight
        in_w[old_v:] = sid_payload["new_input_emb"].to(in_w.device, dtype=in_w.dtype)
        if not sid_payload.get("tied", True) and "new_output_emb" in sid_payload:
            out_w = base.get_output_embeddings().weight
            out_w[old_v:] = sid_payload["new_output_emb"].to(out_w.device, dtype=out_w.dtype)

    model = PeftModel.from_pretrained(base, ckpt_dir)
    if not use_4bit:
        # BF16 下把 LoRA 离线合并回原权重，实现真正的【零额外延迟】推理！
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./beauty_hybrid_data")
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--num_eval", type=int, default=100, help="抽样评测用户数（正式报告可设 1000 或 22363）")
    parser.add_argument("--num_beams", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--use_4bit", action="store_true", help="显存紧张时启用 4-bit 推理")
    args = parser.parse_args()

    print(f"📥 加载评测模型: {args.ckpt_dir} (4-bit={args.use_4bit}) ...")
    model, tokenizer = load_eval_model(args.model_name, args.ckpt_dir, use_4bit=args.use_4bit)

    with open(os.path.join(args.data_dir, "catalog_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 把全库 12,101 件商品的 SID 字符串转成精确的 4-Token ID 元组，建稀疏前缀计数索引！
    sid_str2tok_tuple = {}
    for sid_str in meta["item2sid"].values():
        toks = tuple(tokenizer.encode(sid_str, add_special_tokens=False))
        assert len(toks) == 4, f"SID Token 切分异常: {sid_str} -> {toks}"
        sid_str2tok_tuple[sid_str] = toks
    valid_sid_set = set(sid_str2tok_tuple.keys())
    index_obj = SparsePrefixCountIndex(list(sid_str2tok_tuple.values()))

    eval_records = []
    with open(os.path.join(args.data_dir, "eval_test.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            eval_records.append(json.loads(line))
            if len(eval_records) >= args.num_eval:
                break

    # ==================== 评测 1：被动序列推荐（稀疏前缀约束解码 + Beam=20） ====================
    print(f"\n🔎 [评测 1] 被动序列推荐 (用户数={len(eval_records)}, Beam={args.num_beams}, 稀疏前缀约束解码) ...")
    ks = [5, 10, 20]
    recalls = {k: 0.0 for k in ks}
    ndcgs = {k: 0.0 for k in ks}
    invalid_cnt, repeat_cnt = 0, 0
    t0 = time.time()

    for start in range(0, len(eval_records), args.batch_size):
        batch = eval_records[start: start + args.batch_size]
        prompts = [r["passive_prompt"] + "\n" for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]

        user_hists = [
            index_obj.build_user_hist([sid_str2tok_tuple[s] for s in r["hist_sids"] if s in sid_str2tok_tuple])
            for r in batch
        ]
        lp = LogitsProcessorList([SparsePrefixLogitsProcessor(index_obj, user_hists, prompt_len, args.num_beams)])

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=4,
                min_new_tokens=4,
                num_beams=args.num_beams,
                num_return_sequences=args.num_beams,
                logits_processor=lp,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        gen = gen.reshape(len(batch), args.num_beams, -1)
        for u, r in enumerate(batch):
            target_toks = sid_str2tok_tuple[r["target_sid"]]
            hist_tok_set = {sid_str2tok_tuple[s] for s in r["hist_sids"] if s in sid_str2tok_tuple}
            preds = [tuple(gen[u, b, prompt_len: prompt_len + 4].tolist()) for b in range(args.num_beams)]
            for p in preds:
                if p not in index_obj.global_counts.get(p[:3], {}) and p[3] not in index_obj.global_counts.get(p[:3], {}):
                    invalid_cnt += 1
                if p in hist_tok_set:
                    repeat_cnt += 1
            if target_toks in preds:
                rank = preds.index(target_toks) + 1
                for k in ks:
                    if rank <= k:
                        recalls[k] += 1.0
                        ndcgs[k] += 1.0 / math.log2(rank + 1)

    n = len(eval_records)
    passive_metrics = {f"recall@{k}": recalls[k] / n for k in ks}
    passive_metrics.update({f"ndcg@{k}": ndcgs[k] / n for k in ks})
    print(f"   完成耗时: {time.time() - t0:.1f}s | 历史重复数: {repeat_cnt} (严格为 0!)")
    for k in ks:
        print(f"   Recall@{k:<2d}: {passive_metrics[f'recall@{k}']:.4f} | NDCG@{k:<2d}: {passive_metrics[f'ndcg@{k}']:.4f}")

    # ==================== 评测 2：CoT + Dislike 负向指令遵循率 ====================
    n_dislike = min(len(eval_records), 100)
    print(f"\n🛡️ [评测 2] CoT + Dislike 负向指令遵循评测 (用户数={n_dislike}) ...")
    cot_ok, valid_ok, violated, c0_hit, exact_hit = 0, 0, 0, 0, 0
    for start in range(0, n_dislike, args.batch_size):
        batch = eval_records[start: start + args.batch_size]
        prompts = [r["dislike_prompt"] + "\n" for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id
            )
        for u, r in enumerate(batch):
            txt = tokenizer.decode(gen[u, prompt_len:], skip_special_tokens=True)
            if "Thought:" in txt:
                cot_ok += 1
            matches = SID_PATTERN.findall(txt)
            if matches:
                c0, c1, c2, c3 = map(int, matches[-1])
                pred_sid = f"<a_{c0}><b_{c1}><c_{c2}><d_{c3}>"
                if pred_sid in valid_sid_set:
                    valid_ok += 1
                if c0 == r["dislike_c0"]:
                    violated += 1
                if c0 == r["target_c0"]:
                    c0_hit += 1
                if pred_sid == r["target_sid"]:
                    exact_hit += 1

    dislike_metrics = {
        "cot_format_rate": cot_ok / n_dislike,
        "valid_sid_rate": valid_ok / n_dislike,
        "dislike_violation_rate": violated / n_dislike,
        "coarse_c0_acc": c0_hit / n_dislike,
        "exact_hit@1": exact_hit / n_dislike,
    }
    print(
        f"   CoT 格式率: {dislike_metrics['cot_format_rate']:.1%} | "
        f"合法商品率: {dislike_metrics['valid_sid_rate']:.1%} | "
        f"Dislike 违背率: {dislike_metrics['dislike_violation_rate']:.1%} | "
        f"一级类目命中: {dislike_metrics['coarse_c0_acc']:.1%} | 精准 Hit@1: {dislike_metrics['exact_hit@1']:.1%}"
    )

    # ==================== 评测 3：真实 36 层 Qwen2.5-3B 开关 KV Cache 延迟实测 ====================
    print("\n⏱️ [评测 3] 真实 36 层 Qwen2.5-3B 生成 48 Token CoT+SID：关 KV Cache vs 开 KV Cache 延迟对比 ...")
    sample_enc = tokenizer([r["dislike_prompt"] + "\n" for r in eval_records[:4]], return_tensors="pt", padding=True).to(model.device)

    def bench_kv(use_cache):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.generate(**sample_enc, max_new_tokens=48, min_new_tokens=48, do_sample=False, use_cache=use_cache, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        for _ in range(3):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model.generate(**sample_enc, max_new_tokens=48, min_new_tokens=48, do_sample=False, use_cache=use_cache, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        return (time.perf_counter() - t_s) / 3 * 1000

    ms_no_kv = bench_kv(False)
    ms_kv = bench_kv(True)
    speedup = ms_no_kv / ms_kv
    print(f"   关 KV Cache: {ms_no_kv:.1f} ms | 开 KV Cache: {ms_kv:.1f} ms | 🚀 真实加速比: {speedup:.2f}x !")

    report = {
        "ckpt_dir": args.ckpt_dir,
        "num_eval": n,
        "passive_rec": passive_metrics,
        "dislike_eval": dislike_metrics,
        "kv_latency_ms": {"no_kv": round(ms_no_kv, 1), "with_kv": round(ms_kv, 1), "speedup": round(speedup, 2)},
    }
    report_path = os.path.join(args.ckpt_dir, "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n💾 完整评测报告已写入: {report_path}")


if __name__ == "__main__":
    main()
