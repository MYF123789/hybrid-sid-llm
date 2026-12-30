"""
真实项目 Step 2：在单张 12GB RTX 5070 上，基于 Qwen2.5-3B-Instruct (QLoRA 4-bit)
（或 Qwen2.5-1.5B-Instruct 原生 BF16）完成：
  1. 词表扩充（新增 1,024 个 <a_0>..<d_255> SID 推荐 Token）+ 老词均值初始化
  2. 注册反向传播 Gradient Hook：彻底冻结 15 万个老自然语言词向量，只更新新增的 1,024 个 SID 词向量！（零灾难性遗忘 + 极省显存）
  3. 阶段 1 CPT（增量预训练对齐）：全句算 Loss，让新 SID 与自然语言语义空间对齐
  4. 阶段 2 LoRA SFT（Prompt Loss Masking，labels=-100）：同时掌握被动推荐 + CoT 推理 + Dislike 负向指令遵循！

国内服务器免代理高速下载命令：
    export HF_ENDPOINT=https://hf-mirror.com

1) 先跑 2 分钟冒烟测试验证显存与全流程（强烈建议第一次先加 --smoke_test）：
    python real_qwen_beauty/02_train_cpt_and_sft_qwen.py \
        --model_name Qwen/Qwen2.5-3B-Instruct --use_qlora --smoke_test

2) 冒烟通过后跑完整实验（RTX 5070 约 15~25 分钟）：
    python real_qwen_beauty/02_train_cpt_and_sft_qwen.py \
        --model_name Qwen/Qwen2.5-3B-Instruct --use_qlora \
        --cpt_steps 400 --sft_steps 800 --save_dir ./outputs/qwen3b_beauty_sft
"""

import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def load_jsonl(path, limit=None):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
            if limit and len(data) >= limit:
                break
    return data


# ==================== 数据集定义：CPT（全句算 Loss） vs SFT（Prompt 涂 -100！） ====================
class CPTDataset(Dataset):
    def __init__(self, records, tokenizer, max_len=160):
        self.records = records
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        text = self.records[idx]["text"] + self.tok.eos_token
        ids = self.tok.encode(text, add_special_tokens=False)[: self.max_len]
        return {"input_ids": ids, "labels": list(ids)}  # CPT: 全句每个词都算 Loss！


class SFTDataset(Dataset):
    def __init__(self, records, tokenizer, max_len=224):
        self.records = records
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        # 严格分开编码 Prompt 和 Response，保证 Prompt Loss Masking 边界零误差！
        p_ids = self.tok.encode(r["prompt"] + "\n", add_special_tokens=False)
        r_ids = self.tok.encode(r["response"] + self.tok.eos_token, add_special_tokens=False)

        ids = (p_ids + r_ids)[: self.max_len]
        # 【你亲手练过的核心机制】：Prompt 部分全涂 -100，只对 Response 算 Loss！
        labels = ([-100] * len(p_ids) + r_ids)[: self.max_len]
        return {"input_ids": ids, "labels": labels}


def make_collate_fn(pad_id):
    def collate(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


# ==================== 核心工程：词表扩充 + 均值初始化 + 老词冻结 Hook ====================
def expand_and_prepare_model(args, sid_tokens):
    print(f"📥 正在加载基座模型: {args.model_name} (QLoRA 4-bit={args.use_qlora}) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    old_vocab_size = len(tokenizer)
    num_added = tokenizer.add_tokens(sid_tokens)
    new_vocab_size = len(tokenizer)
    print(f"✅ 词表扩充完成: {old_vocab_size:,} -> {new_vocab_size:,} (新增 {num_added} 个 SID 推荐 Token)")

    if args.use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        # 适合 Qwen2.5-1.5B-Instruct / 0.5B 原生 BF16！
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model.config.use_cache = False  # 训练阶段开 gradient_checkpointing 必须关 use_cache

    # 扩容词嵌入并执行你手写过的【老词均值初始化】！
    model.resize_token_embeddings(new_vocab_size)
    with torch.no_grad():
        in_emb = model.get_input_embeddings().weight
        mean_in = in_emb[:old_vocab_size].mean(dim=0, keepdim=True)
        in_emb[old_vocab_size:] = mean_in
        out_emb = model.get_output_embeddings().weight
        if out_emb is not in_emb:  # 如果没共享权重，lm_head 也同步均值初始化
            mean_out = out_emb[:old_vocab_size].mean(dim=0, keepdim=True)
            out_emb[old_vocab_size:] = mean_out

    # 挂载 LoRA（覆盖全部 Attention 和 SwiGLU FFN 线性层）
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    # 【大厂防灾难性遗忘绝招】：解冻 Embedding 层，但注册 Hook 把老的 15 万个词的梯度清零，只更新新增的 1,024 个 SID！
    in_emb = model.get_input_embeddings().weight
    in_emb.requires_grad_(True)

    def freeze_old_rows_hook(grad):
        grad[:old_vocab_size].zero_()
        return grad

    in_emb.register_hook(freeze_old_rows_hook)
    out_emb = model.get_output_embeddings().weight
    if out_emb is not in_emb:
        out_emb.requires_grad_(True)
        out_emb.register_hook(freeze_old_rows_hook)

    model.print_trainable_parameters()
    return model, tokenizer, old_vocab_size


def run_train_stage(stage_name, model, dataloader, total_steps, grad_accum, lr, emb_lr, use_8bit_optim):
    model.train()
    # 【大厂分层学习率 Differential LR】：新增的 1,024 个 SID 词向量从均值起步需要更大步长 (emb_lr=5*lr)，LoRA 保持温和 lr！
    emb_params, lora_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in name or "lm_head" in name:
            emb_params.append(p)
        else:
            lora_params.append(p)

    param_groups = [
        {"params": lora_params, "lr": lr, "weight_decay": 0.01},
        {"params": emb_params, "lr": emb_lr, "weight_decay": 0.0},
    ]
    trainable_params = lora_params + emb_params
    if use_8bit_optim:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(param_groups)
    else:
        optimizer = torch.optim.AdamW(param_groups)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(total_steps * 0.08)), num_training_steps=total_steps
    )

    data_iter = iter(dataloader)
    optimizer.zero_grad()
    t0 = time.time()
    running_loss = 0.0
    print(f"\n🔥 开始【{stage_name}】总步数={total_steps}, 有效Batch={dataloader.batch_size * grad_accum}, lora_lr={lr}, sid_emb_lr={emb_lr}")

    for step in range(1, total_steps + 1):
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running_loss += step_loss

        if step == 1 or step % max(1, total_steps // 10) == 0 or step == total_steps:
            avg_l = running_loss if step == 1 else running_loss / max(1, total_steps // 10)
            if step != 1:
                running_loss = 0.0
            mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(
                f"   [{stage_name}] Step {step:4d}/{total_steps} | "
                f"Loss: {avg_l:.4f} | PPL: {math.exp(min(avg_l, 20)):.2f} | "
                f"峰值显存: {mem_gb:.2f} GB | 已耗时: {time.time() - t0:.1f}s"
            )


def save_hybrid_checkpoint(model, tokenizer, old_vocab_size, save_dir):
    """精巧保存：只存 LoRA 权重 + 新增的 1,024 行 SID Embedding（仅约 8 MB，绝不冗余存整张 15 万词表！）"""
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir, save_embedding_layers=False)
    tokenizer.save_pretrained(save_dir)
    in_emb = model.get_input_embeddings().weight.detach().cpu()
    out_emb = model.get_output_embeddings().weight.detach().cpu()
    sid_payload = {
        "old_vocab_size": old_vocab_size,
        "new_input_emb": in_emb[old_vocab_size:].clone(),
        "tied": (model.get_output_embeddings().weight is model.get_input_embeddings().weight),
    }
    if not sid_payload["tied"]:
        sid_payload["new_output_emb"] = out_emb[old_vocab_size:].clone()
    torch.save(sid_payload, os.path.join(save_dir, "sid_embeddings.pt"))
    print(f"💾 已保存 LoRA + 1,024 个新 SID 词向量至: {save_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./beauty_hybrid_data")
    parser.add_argument("--save_dir", type=str, default="./outputs/qwen3b_beauty_sft")
    parser.add_argument("--use_qlora", action="store_true", help="3B 在 12GB 显卡上强烈建议开启 4-bit QLoRA")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--cpt_steps", type=int, default=400)
    parser.add_argument("--sft_steps", type=int, default=800)
    parser.add_argument("--cpt_lr", type=float, default=2e-4)
    parser.add_argument("--sft_lr", type=float, default=1.5e-4)
    parser.add_argument("--emb_lr", type=float, default=1e-3, help="新增 SID Embedding 专属高学习率（5x LoRA lr）")
    parser.add_argument("--smoke_test", action="store_true", help="快速 2 分钟冒烟测试（只跑 20 步 CPT + 30 步 SFT）")
    args = parser.parse_args()

    if args.smoke_test:
        args.cpt_steps = 20
        args.sft_steps = 30
        args.save_dir = args.save_dir + "_smoke"
        print("🧪 已开启冒烟测试模式 (--smoke_test)：仅跑 20 步 CPT + 30 步 SFT 验证显存和通路！")

    with open(os.path.join(args.data_dir, "catalog_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    sid_tokens = meta["sid_tokens"]

    model, tokenizer, old_vocab_size = expand_and_prepare_model(args, sid_tokens)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    # 1) 阶段 1：CPT 语义对齐增量预训练
    cpt_data = load_jsonl(os.path.join(args.data_dir, "cpt_corpus.jsonl"), limit=2000 if args.smoke_test else None)
    cpt_loader = DataLoader(CPTDataset(cpt_data, tokenizer), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    run_train_stage("Stage 1 CPT 对齐", model, cpt_loader, args.cpt_steps, args.grad_accum, args.cpt_lr, args.emb_lr, use_8bit_optim=args.use_qlora)

    # 2) 阶段 2：LoRA SFT（被动推荐 + CoT + Dislike 指令微调）
    sft_data = load_jsonl(os.path.join(args.data_dir, "sft_train.jsonl"), limit=2000 if args.smoke_test else None)
    sft_loader = DataLoader(SFTDataset(sft_data, tokenizer), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    run_train_stage("Stage 2 LoRA SFT", model, sft_loader, args.sft_steps, args.grad_accum, args.sft_lr, args.emb_lr * 0.5, use_8bit_optim=args.use_qlora)

    save_hybrid_checkpoint(model, tokenizer, old_vocab_size, args.save_dir)

    # 3) 现场抽 1 条真实 Amazon Beauty 测试用户做 CoT + Dislike 推理演示！
    test_sample = load_jsonl(os.path.join(args.data_dir, "eval_test.jsonl"), limit=1)[0]
    model.eval()
    model.config.use_cache = True
    inputs = tokenizer(test_sample["dislike_prompt"] + "\n", return_tensors="pt").to(model.device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    gen_txt = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    print("\n🔍 --- 真实 Amazon Beauty 测试用户生成效果预览 ---")
    print("【Prompt】\n" + test_sample["dislike_prompt"])
    print("【模型生成】\n" + gen_txt)
    print(f"【真实目标 SID】: {test_sample['target_sid']} | 【禁止推荐的 Dislike 类目】: <a_{test_sample['dislike_c0']}>")


if __name__ == "__main__":
    main()
