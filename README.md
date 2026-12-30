# Hybrid-SID-LLM: 自然语言 × 语义 ID 混合生成式推荐语言模型

从零手写底层原理并端到端落地到 **Qwen2.5-3B-Instruct × Amazon Beauty (22,363 用户 / 12,101 商品)** 的完整混合生成式推荐项目：
**预训练（Pre-training / CPT） $\to$ 有监督指令微调（LoRA SFT） $\to$ 偏好强化对齐（DPO / GRPO） $\to$ 稀疏前缀约束解码 + KV Cache 推理**。

## 仓库目录结构

### 1. 纯 PyTorch 手写核心闯关（底层原理零黑盒）
- `step1_pretrain_from_scratch.py` & `practice_step1_pretrain.py`：从零手写现代 Decoder-Only LLM（RMSNorm + Causal MHA + SwiGLU + Pre-Norm + 错位 Next-Token Loss + 贪心解码）。
- `practice_step2_cpt_and_sft.py`：词表扩充均值初始化 + 手写 `LoRALinear` + CPT 语义对齐 + SFT `Prompt Loss Masking (-100)` + Temperature/Top-K 采样。
- `practice_step3_dpo_and_grpo.py`：手写 DPO（复现并解决 Likelihood Displacement）+ DeepSeek-R1 同款 GRPO 在线强化学习（治好 Dislike 不生效）。
- `practice_step4_kv_constrained_inference.py`：手写 KV Cache + 多用户 Beam 展开防错位 (`repeat_interleave`) 与重排 (`index_select`) + 稀疏前缀计数索引 + BF16 基准。

### 2. 真实 3B 大模型 × Amazon Beauty 端到端实战（单张 12GB RTX 5070 可跑！）
- `real_qwen_beauty/01_prepare_beauty_data.py`：严格 Leave-One-Out 构建 CPT 对齐语料、被动推荐 + CoT/Dislike 混合 SFT 数据、GRPO 验证池与标准测试集。
- `real_qwen_beauty/02_train_cpt_and_sft_qwen.py`：`Qwen2.5-3B-Instruct` 4-bit NF4 QLoRA + 扩充 1,024 SID 词表 + `Gradient Hook` 冻结老词表防灾难性遗忘 + CPT/SFT 两阶段训练（峰值显存 ~6.36 GB）。
- `real_qwen_beauty/03_train_grpo_qwen.py`：单底座双 LoRA (`policy` + 冻结 `ref`) 极省显存 GRPO 在线强化学习，基于推荐命中与 Dislike 负向违背可验证规则奖励对齐。
- `real_qwen_beauty/04_eval_constrained_kv.py`：稀疏前缀计数索引 `LogitsProcessor` 约束 Beam Search 评测（Recall@5/10/20、NDCG@5/10/20、Dislike 违背率、真实 36 层 3B 开关 KV Cache 加速比）。

## 快速运行（RTX 5070 服务器）

```bash
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1

# 1. 构建数据
python real_qwen_beauty/01_prepare_beauty_data.py

# 2. CPT + LoRA SFT (可先加 --smoke_test 冒烟验证)
nohup python -u real_qwen_beauty/02_train_cpt_and_sft_qwen.py \
    --model_name Qwen/Qwen2.5-3B-Instruct --use_qlora \
    --cpt_steps 400 --sft_steps 800 --save_dir ./outputs/qwen3b_beauty_sft > sft.log 2>&1 &

# 3. 单底座双 LoRA GRPO 对齐
nohup python -u real_qwen_beauty/03_train_grpo_qwen.py \
    --sft_dir ./outputs/qwen3b_beauty_sft --save_dir ./outputs/qwen3b_beauty_grpo \
    --grpo_steps 120 > grpo.log 2>&1 &

# 4. 全量/抽样约束解码与 KV Cache 评测对比（分别评 SFT 和 GRPO）
python -u real_qwen_beauty/04_eval_constrained_kv.py --ckpt_dir ./outputs/qwen3b_beauty_sft --num_eval 500
python -u real_qwen_beauty/04_eval_constrained_kv.py --ckpt_dir ./outputs/qwen3b_beauty_grpo --num_eval 500
```
