"""
🎯 动手闯关版 Step 4（手写核心终极关！）：KV Cache + Beam 重排 + 稀疏前缀计数约束解码 + BF16 加速！

这一关直接把你简历最硬核的工程亮点（TIGER 约束解码优化）升级成 Decoder-Only + KV Cache 满血版：
- 🏆 关卡 1：给多头因果注意力装上 KV Cache（验证“开 KV Cache”和“关 KV Cache 全句重算”误差 < 1e-5！）
- 🏆 关卡 2：多用户 Beam Search 的 KV Cache 展开（repeat_interleave 防跨用户错位！）与父路径重排（index_select）
- 🏆 关卡 3：亲手写出你简历里把显存砍掉 47.5% 的王牌算法 —— 稀疏前缀计数索引 (global_count - user_hist_count > 0)
- 🏆 关卡 4：把 KV Cache + 稀疏前缀约束接进多用户 Beam Search，实测关/开 KV Cache 与 BF16 加速比！

运行方式：
    python practice_step4_kv_constrained_inference.py
"""

import math
import time
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F

from step1_pretrain_from_scratch import RMSNorm, SwiGLUFFN


# ==============================================================================
# 🏆 【关卡 1】带 KV Cache 的因果多头自注意力（Prefill & Decode 一行通吃！）
# ==============================================================================
class CachedCausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, past_kv=None):
        """
        输入:
          x:       [B, L_q, D]  (Prefill 时 L_q = 整句长度；Decode 时 L_q = 1！)
          past_kv: None 或 元组 (past_k, past_v)，其中每个张量形状为 [B, H, past_len, d_k]
        目标逻辑:
          1) 投影并拆成多头: Q, K, V 形状均为 [B, H, L_q, d_k]
          2) 处理 KV Cache:
               past_len = 0
               如果 past_kv is not None:
                 解包 past_k, past_v = past_kv
                 记下 past_len = past_k.size(2)
                 沿序列长度维 (dim=2) 把旧的和新的拼起来:
                   K = torch.cat([past_k, K], dim=2)  # [B, H, L_k, d_k]
                   V = torch.cat([past_v, V], dim=2)  # [B, H, L_k, d_k]
               保存 present_kv = (K, V)，记下总长 L_k = K.size(2)
          3) 算缩放点积注意力 + 兼容 Prefill/Decode 的因果掩码:
               scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
               allowed = torch.ones(L_q, L_k, device=x.device, dtype=torch.bool).tril(diagonal=past_len)
               weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
          4) 加权求和、拼回多头 [B, L_q, D]、过 self.W_o
          5) 返回 (out, present_kv)
        """
        B, L_q, D = x.shape
        # TODO (关卡 1, 约 14~16 行代码): 完成带 KV Cache 的前向计算，返回 out, present_kv
        raise NotImplementedError("请先完成【关卡 1】：CachedCausalSelfAttention.forward")


class CachedDecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CachedCausalSelfAttention(d_model, num_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x, past_kv=None):
        attn_out, present_kv = self.attn(self.norm1(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, present_kv


class CachedHybridLLM(nn.Module):
    """支持 KV Cache 的现代 Decoder-Only 混合语言模型（带绝对位置偏移 pos_offset！）"""
    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=3, d_ff=256, max_len=128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([CachedDecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids, past_kvs=None):
        # past_kvs: None 或 长度为 num_layers 的列表，每层存 (K, V)
        B, L = input_ids.shape
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)
        # 【关键细节！】Decode 阶段只输第 past_len 个词，位置编码必须从 past_len 开始算，不能从 0 开始！
        pos = torch.arange(past_len, past_len + L, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        new_kvs = []
        for i, layer in enumerate(self.layers):
            layer_past = None if past_kvs is None else past_kvs[i]
            x, present_kv = layer(x, past_kv=layer_past)
            new_kvs.append(present_kv)

        logits = self.lm_head(self.final_norm(x))
        return logits, new_kvs


# ==============================================================================
# 🏆 【关卡 2】多用户 Beam Search 的 KV Cache 展开与父路径重排（防错位核心！）
# ==============================================================================
def expand_kv_for_beams(past_kvs, num_beams):
    """
    【关卡 2-A】Prefill 完 B 个用户的历史 Prompt 后，每层 KV 形状为 [B, H, L, d_k]。
    现在要给每个用户展开 num_beams 条候选路径 -> [B * num_beams, H, L, d_k]！
    ⚠️ 千万别写成 .repeat(num_beams, 1, 1, 1)（那就是你简历里修掉的多用户错位 Bug！！）
    必须按用户连续分块展开: k.repeat_interleave(num_beams, dim=0) 和 v.repeat_interleave(num_beams, dim=0)！
    返回展开后的新列表 [(k_exp, v_exp) for k, v in past_kvs]
    """
    # TODO (关卡 2-A, 约 1~4 行代码): 对每一层的 (k, v) 用 repeat_interleave 沿 dim=0 展开
    raise NotImplementedError("请先完成【关卡 2-A】：expand_kv_for_beams")


def reorder_kv_cache(past_kvs, beam_idx):
    """
    【关卡 2-B】每走完 1 步 Beam Search，选出的新 Top-K 路径可能多条都来自同一个父 Beam！
    输入:
      past_kvs: 列表，每层 (k, v) 形状 [B * num_beams, H, L, d_k]
      beam_idx: 形状 [B * num_beams] 的整数索引，表示新一行应该继承旧缓存的哪一行！
    目标逻辑:
      对每一层的 k 和 v，用 k.index_select(0, beam_idx) 和 v.index_select(0, beam_idx) 重新排队！
    返回重排后的新列表 [(k_new, v_new) for k, v in past_kvs]
    """
    # TODO (关卡 2-B, 约 1~4 行代码): 对每一层的 (k, v) 用 index_select 沿第 0 维重排
    raise NotImplementedError("请先完成【关卡 2-B】：reorder_kv_cache")


# ==============================================================================
# 🏆 【关卡 3】亲手实现你简历显存暴降 47.5% 的王牌：稀疏前缀计数索引！
# ==============================================================================
class SparsePrefixCountIndex:
    """
    把全库 N 件合法商品的 SID（例如 3 位编码元组 (c1, c2, c3)）离线建成稀疏前缀计数表：
      global_counts[prefix_tuple][next_token] = 该前缀分支底下包含多少件全库合法商品！
    在线给用户 u 过滤历史已购商品时，只需建一个极小的 user_hist_counts（只存用户买过的那几件！），
    判断下一跳 next_token 是否合法只需 O(1) 减法:
      global_counts[prefix][tok] - user_hist_counts[prefix][tok] > 0 !
    """
    def __init__(self, all_item_sids):
        self.global_counts = self._build_prefix_counts(all_item_sids)

    @staticmethod
    def _build_prefix_counts(item_sids):
        """
        【关卡 3-A】给定商品 SID 列表，例如 [(10, 20, 30), (10, 20, 31), (10, 25, 32)]：
        返回嵌套字典 counts: counts[prefix][next_tok] = 数量
        例如上面的 3 件商品应该统计出：
          counts[()][10]       = 3   (空前缀 () 后接 10 底下共有 3 件商品)
          counts[(10,)][20]    = 2   (前缀 (10,) 后接 20 底下共有 2 件商品)
          counts[(10,)][25]    = 1
          counts[(10, 20)][30] = 1
          counts[(10, 20)][31] = 1
          counts[(10, 25)][32] = 1
        提示:
          counts = defaultdict(lambda: defaultdict(int))
          外层遍历每件商品 sid in item_sids:
            内层遍历每一位 step in range(len(sid)):
              prefix = tuple(sid[:step])
              next_tok = sid[step]
              counts[prefix][next_tok] += 1
          return counts
        """
        # TODO (关卡 3-A, 约 6 行代码): 统计每个 (前缀 -> 下一位码本) 底下的商品件数
        raise NotImplementedError("请先完成【关卡 3-A】：SparsePrefixCountIndex._build_prefix_counts")

    def build_user_history_counts(self, user_bought_sids):
        # 复用你刚写的 _build_prefix_counts，只对用户历史买过的那几件商品建极稀疏扣减表！
        return self._build_prefix_counts(user_bought_sids)

    def get_allowed_next_tokens(self, prefix, user_hist_counts):
        """
        【关卡 3-B】给定当前已生成的 SID 前缀元组 prefix（如 () 或 (10,) 或 (10, 20)）
        和当前用户的稀疏历史计数表 user_hist_counts：
        目标逻辑:
          1) 取出该前缀在全库的所有候选分支: cand_dict = self.global_counts.get(prefix, {})
          2) 取出该前缀在用户历史里的已购计数: hist_dict = user_hist_counts.get(prefix, {})
          3) 挑出所有满足 (g_cnt - hist_dict.get(tok, 0) > 0) 的 tok 组成列表 allowed 返回！
        """
        # TODO (关卡 3-B, 约 4~5 行代码): 做 O(1) 减法返回所有剩余未购商品数 > 0 的合法下一跳 Token
        raise NotImplementedError("请先完成【关卡 3-B】：SparsePrefixCountIndex.get_allowed_next_tokens")


# ==============================================================================
# 🏆 【关卡 4】在解码打分上应用稀疏前缀约束掩码（把所有非法/已购下一跳置为 -inf！）
# ==============================================================================
def apply_sparse_constraint_mask(log_probs, generated_sids, user_hist_list, index_obj, num_beams):
    """
    输入:
      log_probs:      [B * num_beams, V]  当前这一步模型对全词表算出的 log_softmax 分数
      generated_sids: [B * num_beams, step] 当前每条 Beam 已经生成的 SID 前缀（第 0 步时 step=0）
      user_hist_list: 长度为 B 的列表，user_hist_list[u] 是第 u 个用户的稀疏历史计数表
      index_obj:      SparsePrefixCountIndex 实例
      num_beams:      每个用户的束宽

    目标逻辑:
      1) 先建一个全为 -inf 的遮罩分数张量: masked = torch.full_like(log_probs, float("-inf"))
      2) 遍历每一行 row in range(log_probs.size(0)):
           a) 【防跨用户错位！】算出这一行属于第几个用户: u = row // num_beams
           b) 拿出这一行已经生成的 SID 前缀元组: prefix = tuple(generated_sids[row].tolist())
           c) 调 index_obj.get_allowed_next_tokens(prefix, user_hist_list[u]) 拿到合法下一跳列表 allowed
           d) 如果 allowed 非空，把 log_probs[row, allowed] 的真实分数填回 masked[row, allowed]！
      3) 返回 masked
    """
    # TODO (关卡 4, 约 7~8 行代码): 精准映射 user_id = row // num_beams 并只放行合法未购下一跳！
    raise NotImplementedError("请先完成【关卡 4】：apply_sparse_constraint_mask")


# ==================== 完整多用户约束 Beam Search 引擎（支持开关 KV Cache 对比！） ====================
@torch.no_grad()
def constrained_beam_search(model, prompt_ids, user_bought_list, index_obj, sid_len=3, num_beams=4, use_kv_cache=True):
    device = prompt_ids.device
    B, L_prompt = prompt_ids.shape
    V = model.lm_head.weight.size(0)
    user_hist_counts = [index_obj.build_user_history_counts(h) for h in user_bought_list]

    # Step 0: Prefill 历史 Prompt（只算 1 次！）
    logits, past_kvs = model(prompt_ids, past_kvs=None)
    first_logp = F.log_softmax(logits[:, -1, :].float(), dim=-1)  # [B, V]

    # 第 0 步：在全词表上先做用户级稀疏约束（此时 generated_sids 为空前缀）
    empty_prefix = torch.empty((B, 0), dtype=torch.long, device=device)
    first_logp = apply_sparse_constraint_mask(first_logp, empty_prefix, user_hist_counts, index_obj, num_beams=1)

    # 每个用户挑前 num_beams 个第 1 位码本
    beam_scores, first_toks = torch.topk(first_logp, num_beams, dim=-1)  # [B, num_beams]
    beam_scores = beam_scores.reshape(B * num_beams)                     # [B * num_beams]
    gen_sids = first_toks.reshape(B * num_beams, 1)                      # [B * num_beams, 1]

    # 同步按用户连续分块展开 Prompt 和 KV Cache！
    full_seqs = torch.cat([prompt_ids.repeat_interleave(num_beams, dim=0), gen_sids], dim=1)
    if use_kv_cache:
        past_kvs = expand_kv_for_beams(past_kvs, num_beams)

    # 后续步（生成第 2 ~ sid_len 位码本）
    for _ in range(1, sid_len):
        if use_kv_cache:
            # 开 KV Cache：只喂刚生成的最后 1 个词！[B*beam, 1]
            step_logits, past_kvs = model(gen_sids[:, -1:], past_kvs=past_kvs)
        else:
            # 关 KV Cache：每一步都傻傻把整句从头重算一遍！[B*beam, L_cur]
            step_logits, _ = model(full_seqs, past_kvs=None)

        step_logp = F.log_softmax(step_logits[:, -1, :].float(), dim=-1)  # [B*beam, V]
        step_logp = apply_sparse_constraint_mask(step_logp, gen_sids, user_hist_counts, index_obj, num_beams)

        # 累加总分 -> 按每个用户自己的 [num_beams * V] 候选池里挑新 Top-num_beams
        total_scores = beam_scores.unsqueeze(1) + step_logp              # [B*beam, V]
        total_scores = total_scores.reshape(B, num_beams * V)            # [B, beam*V]
        top_scores, top_indices = torch.topk(total_scores, num_beams, dim=-1)  # [B, beam]

        parent_beam = top_indices // V                                   # 源自本用户上一轮哪条旧 Beam (0..beam-1)
        next_tok = top_indices % V                                       # 选出的新码本 ID (0..V-1)

        # 转成全局行下标 [B * beam] 用于重排历史序列和 KV Cache！
        user_offsets = (torch.arange(B, device=device) * num_beams).unsqueeze(1)
        global_parent_idx = (user_offsets + parent_beam).reshape(B * num_beams)

        beam_scores = top_scores.reshape(B * num_beams)
        gen_sids = torch.cat([gen_sids.index_select(0, global_parent_idx), next_tok.reshape(-1, 1)], dim=1)
        full_seqs = torch.cat([full_seqs.index_select(0, global_parent_idx), next_tok.reshape(-1, 1)], dim=1)
        if use_kv_cache:
            past_kvs = reorder_kv_cache(past_kvs, global_parent_idx)

    return gen_sids.reshape(B, num_beams, sid_len), beam_scores.reshape(B, num_beams)


# ==================== 自动化闯关验收器 ====================
def run_checkpoints():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 启动 Step 4 (KV Cache + 稀疏前缀约束解码 + BF16) 闯关验收 (设备: {device}) ...\n")

    # ---------- 验收关卡 1：KV Cache 数学等价性校验 ----------
    model = CachedHybridLLM(vocab_size=64, d_model=128, num_heads=4, num_layers=3, d_ff=256).to(device).eval()
    x_full = torch.randint(0, 64, (2, 12), device=device)
    with torch.no_grad():
        logits_no_cache, _ = model(x_full, past_kvs=None)
        # 分两步跑 KV Cache：先 Prefill 前 10 个词，再逐词 Decode 第 11、12 个词
        _, kvs = model(x_full[:, :10], past_kvs=None)
        logits_step11, kvs = model(x_full[:, 10:11], past_kvs=kvs)
        logits_step12, kvs = model(x_full[:, 11:12], past_kvs=kvs)

    diff11 = (logits_no_cache[:, 10:11, :] - logits_step11).abs().max().item()
    diff12 = (logits_no_cache[:, 11:12, :] - logits_step12).abs().max().item()
    assert diff11 < 1e-4 and diff12 < 1e-4, f"开/关 KV Cache 数值不一致！max_diff={max(diff11, diff12)}"
    print(f"✅ 【关卡 1 通过！】开/关 KV Cache 逐词解码 100% 数学等价（最大误差 {max(diff11, diff12):.2e}）！")

    # ---------- 验收关卡 2：Beam 展开与 KV Cache 重排 ----------
    B_test, H_test, L_test, D_test = 2, 4, 5, 16
    sample_kvs = [(torch.arange(B_test, device=device).float().view(B_test, 1, 1, 1).expand(B_test, H_test, L_test, D_test).clone(),
                   torch.zeros(B_test, H_test, L_test, D_test, device=device))]
    exp_kvs = expand_kv_for_beams(sample_kvs, num_beams=3)
    assert exp_kvs[0][0].shape == (6, H_test, L_test, D_test), "expand_kv_for_beams 形状不对！"
    # 关键验收：第 0,1,2 行必须全属于用户 0（值全为 0），绝不能出现 .repeat 错位成 [0,1,0,1,...]！
    row_owners = exp_kvs[0][0][:, 0, 0, 0].tolist()
    assert row_owners == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], f"检测到多用户错位 Bug！行归属竟是 {row_owners}（检查是否误用了 repeat！）"

    reordered = reorder_kv_cache(exp_kvs, torch.tensor([3, 3, 0, 1, 5, 2], device=device))
    assert reordered[0][0][:, 0, 0, 0].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 0.0], "reorder_kv_cache 重排索引不对！"
    print("✅ 【关卡 2 通过！】多用户 KV Cache 展开（防错位）与父路径重排完全正确！")

    # ---------- 验收关卡 3：稀疏前缀计数索引 ----------
    catalog = [
        (10, 20, 30), (10, 20, 31), (10, 25, 32),
        (11, 21, 33), (11, 21, 34), (12, 22, 35),
    ]
    idx_obj = SparsePrefixCountIndex(catalog)
    u0_hist = idx_obj.build_user_history_counts([(10, 20, 30), (10, 20, 31)])  # 用户0买光了 (10, 20) 底下所有商品！
    assert idx_obj.get_allowed_next_tokens((10,), u0_hist) == [25], "前缀 (10,) 底下 20 已被买光，必须只放行 [25]！"
    assert idx_obj.get_allowed_next_tokens((10, 20), u0_hist) == [], "前缀 (10, 20) 底下已全被买光，必须返回空列表 []！"
    print("✅ 【关卡 3 通过！】稀疏前缀计数索引精准封死空号与已购死胡同！")

    # ---------- 验收关卡 4：完整多用户约束 Beam Search + 真实延迟基准对比 ----------
    prompts = torch.randint(0, 64, (2, 20), device=device)
    bought = [
        [(10, 20, 30), (10, 20, 31)],   # 用户 0 买过这 2 件
        [(11, 21, 33)],                 # 用户 1 买过这 1 件
    ]
    sids_no_kv, scores_no_kv = constrained_beam_search(model, prompts, bought, idx_obj, sid_len=3, num_beams=3, use_kv_cache=False)
    sids_kv, scores_kv = constrained_beam_search(model, prompts, bought, idx_obj, sid_len=3, num_beams=3, use_kv_cache=True)

    assert torch.equal(sids_no_kv, sids_kv), "开/关 KV Cache 生成的有序 Top-3 商品必须 100% 一致！"
    assert (scores_no_kv - scores_kv).abs().max().item() < 1e-4, "开/关 KV Cache 路径得分不一致！"
    for u in range(2):
        rec_set = [tuple(x.tolist()) for x in sids_kv[u]]
        for item in rec_set:
            assert item in catalog, f"用户 {u} 生成了非法空号商品 {item}！"
            assert item not in bought[u], f"用户 {u} 重复推荐了历史已购商品 {item}！"
        print(f"   用户 {u} 合法有序 Top-3 推荐: {rec_set} (已精准排除历史 {bought[u]})")

    # 真实 GPU 延迟基准测试（Batch=16, Prompt长=64, Beam=16，生成 8 步）
    bench_prompts = torch.randint(0, 64, (16, 64), device=device)
    bench_catalog = [(a, b, c) for a in range(10, 18) for b in range(20, 28) for c in range(30, 34)]
    bench_idx = SparsePrefixCountIndex(bench_catalog)
    bench_bought = [[bench_catalog[i]] for i in range(16)]

    def bench(use_kv, use_bf16):
        # 预热一次
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device == "cuda")):
            constrained_beam_search(model, bench_prompts, bench_bought, bench_idx, sid_len=3, num_beams=16, use_kv_cache=use_kv)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device == "cuda")):
                constrained_beam_search(model, bench_prompts, bench_bought, bench_idx, sid_len=3, num_beams=16, use_kv_cache=use_kv)
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 5 * 1000

    t_fp32_nokv = bench(use_kv=False, use_bf16=False)
    t_fp32_kv = bench(use_kv=True, use_bf16=False)
    t_bf16_kv = bench(use_kv=True, use_bf16=True)

    print("\n🎉 【关卡 4 通过！手写核心 4 大步骤全部完美通关！】")
    print(f"   ⏱️ 推理延迟对比 (Batch=16, Prompt=64, Beam=16):")
    print(f"      1) FP32 关 KV Cache: {t_fp32_nokv:.2f} ms")
    print(f"      2) FP32 开 KV Cache: {t_fp32_kv:.2f} ms (加速 {t_fp32_nokv / t_fp32_kv:.2f}x)")
    print(f"      3) BF16 开 KV Cache: {t_bf16_kv:.2f} ms (加速 {t_fp32_nokv / t_bf16_kv:.2f}x)")


if __name__ == "__main__":
    run_checkpoints()
