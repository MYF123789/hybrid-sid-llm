# Hybrid-SID-LLM: 自然语言 × 语义 ID 混合生成式推荐语言模型

从零手写并端到端实现**「自然语言 Token + 推荐 Semantic ID (SID) Token」混合语言模型**的完整生命周期：**预训练（Pre-training / CPT） → 有监督微调（SFT） → 偏好强化对齐（DPO / GRPO） → 高效约束推理（KV Cache + 稀疏前缀计数索引）**。

## 项目路线与代码结构

- `step1_pretrain_from_scratch.py`：**【阶段 B1-上】从零手写现代 Decoder-Only 混合语言模型预训练**（RMSNorm + Causal MHA + SwiGLU + Pre-Norm + Next-Token Prediction）。
- `step2_vocab_cpt_and_sft.py` *(待实现)*：**【阶段 B1-下 & B2】开源基座扩充 SID 词表 + 语义对齐增量预训练 (CPT) + 带 Prompt Loss Masking 与 LoRA 的多任务 SFT**（CoT 推理 + Dislike 正负向指令）。
- `step3_dpo_and_grpo.py` *(待实现)*：**【阶段 B3】手写 DPO 与 GRPO 后训练对齐**（基于推荐命中与 Dislike 负向指令违背惩罚的可验证规则奖励）。
- `step4_constrained_kv_inference.py` *(待实现)*：**【阶段 B4】开启 BF16 + KV Cache + 稀疏前缀计数索引的约束 Beam Search 推理与评测**。

## 快速运行

```bash
pip install -r requirements.txt
python step1_pretrain_from_scratch.py
```
