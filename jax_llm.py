#!/usr/bin/env python3
"""Pure-JAX LLM inference, Qwen3 embedding, 32B A/B judging, and 7B persona distillation engine.

Extracted directly from our TPU v6e experimental runners (1,733,951 unique cached prefills
and 46,362 distilled profiles; zero PyTorch / transformers runtime dependency).

Includes:
  1. StreamingSafetensorsFile & FastHFTokenizer (Rust `tokenizers` + Jinja2 chat templates)
  2. Sharded pure-JAX Transformer (`jax.lax.scan` + `jax.nn.dot_product_attention` + 2D DPxTP Mesh):
     - `encode_texts_qwen3_jax`: Matryoshka 256-dim Qwen3-Embedding-0.6B with QK-norm & EOS pooling
     - `JAXPreferenceJudge`: bucketed 2D DPxTP single-step top-20 logprob A/B judge (7B & 32B)
     - `JAXPersonaDistiller`: pure-JAX KV-cached greedy autoregressive generator (7B distillation)
  3. Exact verbatim prompts & distillation audit utilities (Appendix C):
     - Unconstrained 7B distillation prompt
     - Step 1 Count-Grounded causal demo stats (`compute_causal_demo_stats`) & grounded prompt
     - Step 2 Quality-Anchored judge header
     - Deterministic hygiene, verdict-artifact, 4-gram repetition, & Bullet-1 polarity compliance audit
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import expit, logsumexp


# ============================================================================
# 1. Exact Verbatim Prompt Templates & Audit Regexes (Appendix C)
# ============================================================================
JUDGE_SYSTEM_PROMPT = (
    "You are an expert personalized preference judge. You infer a specific user's "
    "preferences from their past choices between two assistant responses and predict "
    "which response they prefer on a new item. Answer with a single letter: A or B."
)

JUDGE_USER_HEADER_K0 = (
    "Predict which response a user would prefer for the final item. Answer with exactly A or B."
)

JUDGE_USER_HEADER_KPOS = (
    "You will infer this user's response preferences by contrasting the preferred vs. "
    "rejected responses across the labeled examples below (including conciseness vs. "
    "detail, tone, formatting/structure, directness vs. hedging, and reasoning style).\n"
    "Prioritize this user's demonstrated preferences even when they differ from generic "
    "lengthy assistant responses.\n"
    "Predict which response this user preferred for the final item. Answer with exactly A or B."
)

UNCONSTRAINED_DISTILL_SYS_PROMPT = (
    "You are a concise user preference analyst. Given past pairwise choices made by a single user "
    "(showing which assistant response they preferred over a rejected response), summarize this user's "
    "stable response preferences in 3 to 6 short bullet points."
)

GROUNDED_DISTILL_SYS_PROMPT = (
    "You are an objective, evidence-grounded user preference analyst. Given past pairwise choices made by a single user "
    "and their exact observed length and formatting counts, summarize this user's actual preferences in 3 to 5 short "
    "bullet points without injecting generic conciseness stereotypes."
)

FALLBACK_PROFILE = "- Prefers clear, accurate, and directly helpful responses."

DISTILL_HEADER_AGGRESSIVE = (
    "Below is a concise profile of this specific user's preferences inferred from their past choices. "
    "Prioritize this user's demonstrated preferences even when they differ from generic lengthy assistant responses.\n"
    "Predict which response this user preferred for the final item. Answer with exactly A or B."
)

DISTILL_HEADER_QUALITY = (
    "First evaluate the overall helpfulness, accuracy, and relevance of both responses to the user's prompt. "
    "Then use the user preference profile below to weigh style, detail, tone, and formatting trade-offs—and to "
    "resolve close calls—rather than overriding clear quality gaps.\n"
    "Predict which response this user preferred for the final item. Answer with exactly A or B."
)

VERDICT_ARTIFACT_RE = re.compile(
    r"\[\[[AB]\]\]|Response [AB] is better|User preferred:|Final verdict|Answer:\s*[AB]",
    re.IGNORECASE,
)
_RE_BULLET = re.compile(r"(^|\n)\s*([-*•]|\d+\.)\s+")
_RE_CONCISE = re.compile(r"\b(concise|brief|short|shorter|succinct|compact|terse)\b", re.IGNORECASE)
_RE_DETAILED = re.compile(r"\b(detail|detailed|thorough|comprehensive|longer|elaborate|in-depth|extensive|rich)\b", re.IGNORECASE)
_RE_BALANCED = re.compile(r"\b(depend|depends|context|balanc|varies|adapt|flexible|neither|no fixed)\b", re.IGNORECASE)


# ==============================================================================
# 2. Prompt Builders, Grounded Distillation Stats, Hygiene/Polarity Audit, & Scoring
# ==============================================================================
def truncate_text(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    return s if len(s) <= max_chars else s[: max_chars - 3].rstrip() + "..."


def demo_winner_is_a(pair_id: str) -> bool:
    """Deterministic 50/50 hash assignment for demo response ordering."""
    return (hashlib.sha256(str(pair_id).encode("utf-8")).digest()[0] % 2) == 0


def build_judge_user_prompt(
    demo_rows: Sequence[Dict[str, Any]],
    target_row: Dict[str, Any],
    target_win_is_a: bool,
    max_prompt_chars: int = 1200,
    max_response_chars: int = 1800,
) -> str:
    """Build exact zero-shot (K=0) or contrastive K-shot user prompt (pair-hashed A/B demo slots)."""
    t_resp_a = target_row["response_win"] if target_win_is_a else target_row["response_lose"]
    t_resp_b = target_row["response_lose"] if target_win_is_a else target_row["response_win"]

    if not demo_rows:
        chunks = [JUDGE_USER_HEADER_K0, ""]
    else:
        chunks = [JUDGE_USER_HEADER_KPOS, ""]
        for idx, drow in enumerate(demo_rows, start=1):
            pid = drow.get("pair_id", f"demo_{idx}:{drow.get('prompt', '')[:64]}")
            win_is_a = demo_winner_is_a(pid)
            r_a = drow["response_win"] if win_is_a else drow["response_lose"]
            r_b = drow["response_lose"] if win_is_a else drow["response_win"]
            pref_lbl = "A" if win_is_a else "B"
            chunks.append(
                f"=== Past Example {idx} ===\n"
                f"User prompt: {truncate_text(drow['prompt'], max_prompt_chars)}\n"
                f"[A] {truncate_text(r_a, max_response_chars)}\n"
                f"[B] {truncate_text(r_b, max_response_chars)}\n"
                f"User preferred: {pref_lbl}\n"
            )

    chunks.extend([
        "=== Final item ===",
        f"User prompt: {truncate_text(target_row['prompt'], max_prompt_chars)}",
        f"[A] {truncate_text(t_resp_a, max_response_chars)}",
        f"[B] {truncate_text(t_resp_b, max_response_chars)}",
    ])
    return "\n".join(chunks)


def build_unconstrained_distill_prompt(
    sorted_drows: Sequence[Dict[str, Any]],
    is_multiturn: bool = False,
    resp_scale: float = 1.0,
) -> str:
    """Unconstrained 7B persona distillation user prompt (baseline showing 81.8% conciseness bias)."""
    if len(sorted_drows) <= 4:
        d_pmax = 400 if is_multiturn else 500
        d_rmax = max(160, int(900 * resp_scale))
    else:
        d_pmax = 250 if is_multiturn else 300
        d_rmax = max(120, int(500 * resp_scale))
    chunks = [
        "Analyze this user's past pairwise response choices below and summarize their personal preferences "
        "across verbosity/conciseness, formatting/structure (lists vs. prose), directness vs. hedging/nuance, "
        "tone, and reasoning depth.\n\n"
        "Rules:\n"
        '- Output ONLY 3 to 5 short bullet points starting with "- ".\n'
        "- Keep the entire summary under 90 words.\n"
        '- Be specific and contrastive (e.g., "Prefers X over Y"); do not reference example numbers, "Response A/B", or make a verdict.\n'
        "- Focus on transferable style, structure, and communication preferences rather than one-off prompt topics.\n"
    ]
    for idx, drow in enumerate(sorted_drows, start=1):
        chunks.append(
            f"=== Past Choice {idx} ===\n"
            f"User prompt: {truncate_text(drow['prompt'], d_pmax)}\n"
            f"[Preferred Response]: {truncate_text(drow['response_win'], d_rmax)}\n"
            f"[Rejected Response]: {truncate_text(drow['response_lose'], d_rmax)}\n"
        )
    return "\n".join(chunks)


def compute_causal_demo_stats(sorted_drows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Strictly causal observable length and markdown counts computed over the K demos only."""
    k = len(sorted_drows)
    w_wins = [len((r["response_win"] or "").split()) for r in sorted_drows]
    w_loses = [len((r["response_lose"] or "").split()) for r in sorted_drows]
    n_longer = sum(int(ww > wl) for ww, wl in zip(w_wins, w_loses))
    n_shorter = sum(int(ww < wl) for ww, wl in zip(w_wins, w_loses))
    b_wins = [len(_RE_BULLET.findall(r["response_win"] or "")) for r in sorted_drows]
    b_loses = [len(_RE_BULLET.findall(r["response_lose"] or "")) for r in sorted_drows]

    if n_longer > k / 2.0:
        obs_pol, obs_lbl = "detailed", "LONGER / MORE DETAILED"
    elif n_shorter > k / 2.0:
        obs_pol, obs_lbl = "concise", "SHORTER / MORE CONCISE"
    else:
        obs_pol, obs_lbl = "balanced", "BALANCED / CONTEXT-DEPENDENT (no consistent length bias)"

    return {
        "obs_k": k,
        "obs_n_longer": n_longer,
        "obs_n_shorter": n_shorter,
        "obs_n_tie": k - n_longer - n_shorter,
        "mean_w_win": int(round(float(np.mean(w_wins)))) if w_wins else 0,
        "mean_w_lose": int(round(float(np.mean(w_loses)))) if w_loses else 0,
        "n_more_bullets": sum(int(bw > bl) for bw, bl in zip(b_wins, b_loses)),
        "n_fewer_bullets": sum(int(bw < bl) for bw, bl in zip(b_wins, b_loses)),
        "obs_len_polarity": obs_pol,
        "obs_len_label": obs_lbl,
    }


def build_grounded_distill_prompt(
    sorted_drows: Sequence[Dict[str, Any]],
    stats: Dict[str, Any],
    resp_scale: float = 1.0,
) -> str:
    """Step-1 Count-Grounded distillation prompt injecting exact empirical counts."""
    if len(sorted_drows) <= 4:
        d_pmax, d_rmax = 500, max(160, int(900 * resp_scale))
    else:
        d_pmax, d_rmax = 300, max(120, int(500 * resp_scale))
    k = stats["obs_k"]
    chunks = [
        "Analyze this user's past pairwise response choices below and summarize their actual personal preferences "
        "across detail/length, formatting/structure (lists vs. prose), directness vs. hedging/nuance, tone, and reasoning depth.\n\n"
        f"=== Verified Empirical Statistics Across These {k} Past Choices ===\n"
        f"- Length: User chose the LONGER response in {stats['obs_n_longer']}/{k} pairs and the SHORTER response in "
        f"{stats['obs_n_shorter']}/{k} pairs (mean preferred length: {stats['mean_w_win']} words vs. rejected: "
        f"{stats['mean_w_lose']} words). Observed length tendency: {stats['obs_len_label']}.\n"
        f"- Formatting: User chose the response with MORE bullet/numbered items in {stats['n_more_bullets']}/{k} pairs "
        f"and FEWER in {stats['n_fewer_bullets']}/{k} pairs.\n\n"
        "Strict Grounding Rules:\n"
        '- Output ONLY 3 to 5 short bullet points starting with "- " (under 90 words total).\n'
        "- Bullet 1 MUST faithfully match the observed length tendency above:\n"
        "  * If observed length tendency is LONGER / MORE DETAILED, explicitly state that this user prefers thorough, detailed, or comprehensive responses over brief ones (NEVER claim they prefer concise or brief responses).\n"
        "  * If observed length tendency is SHORTER / MORE CONCISE, explicitly state that this user prefers concise, direct responses over lengthy ones.\n"
        "  * If observed length tendency is BALANCED / CONTEXT-DEPENDENT, explicitly state that response length depends on the prompt and quality rather than a fixed brevity or verbosity preference.\n"
        '- Base every remaining bullet strictly on observable contrasts between [Preferred Response] and [Rejected Response]; do not reference example numbers, "Response A/B", or issue a verdict.\n'
    ]
    for idx, drow in enumerate(sorted_drows, start=1):
        chunks.append(
            f"=== Past Choice {idx} ===\n"
            f"User prompt: {truncate_text(drow['prompt'], d_pmax)}\n"
            f"[Preferred Response]: {truncate_text(drow['response_win'], d_rmax)}\n"
            f"[Rejected Response]: {truncate_text(drow['response_lose'], d_rmax)}\n"
        )
    return "\n".join(chunks)


def classify_bullet1_polarity(cleaned_text: str) -> str:
    """Left-of-'over' polarity classifier on Bullet #1 (concise / detailed / balanced / other)."""
    lines = [ln.strip() for ln in cleaned_text.strip().splitlines() if ln.strip()]
    if not lines:
        return "other"
    b1 = lines[0].lower()
    left = re.split(r"\b(?:over|rather than|instead of|vs\.?)\b", b1, maxsplit=1)[0]
    has_bal = bool(_RE_BALANCED.search(left) or "depends on" in b1 or "no fixed" in b1)
    has_con = bool(_RE_CONCISE.search(left))
    has_det = bool(_RE_DETAILED.search(left))
    if has_bal and not (has_con and not has_det) and not (has_det and not has_con):
        return "balanced"
    if has_con and not has_det:
        return "concise"
    if has_det and not has_con:
        return "detailed"
    if has_bal:
        return "balanced"
    return "other"


def hygiene_and_polarity_check(
    raw_text: str,
    obs_len_polarity: str,
    fallback: str = FALLBACK_PROFILE,
) -> Dict[str, Any]:
    """Deterministic bullet extraction, verdict/4-gram-loop guard, and polarity compliance audit."""
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    bullets = []
    for ln in lines:
        if ln.startswith(("- ", "* ", "• ")):
            bullets.append("- " + ln[2:].strip())
        elif bullets:
            break
    kept, tot = [], 0
    for b in bullets[:5]:
        if tot + len(b) + (1 if kept else 0) > 650 and kept:
            break
        kept.append(b)
        tot += len(b) + (1 if len(kept) > 1 else 0)
    cleaned = "\n".join(kept) if kept else raw_text.strip()[:650]
    has_verdict = bool(VERDICT_ARTIFACT_RE.search(raw_text))
    words = re.findall(r"\w+", cleaned.lower())
    ng: Dict[Tuple[str, ...], int] = {}
    for i in range(max(0, len(words) - 3)):
        k = tuple(words[i : i + 4])
        ng[k] = ng.get(k, 0) + 1
    max_4g = max(ng.values()) if ng else 0
    used_fb = bool(len(cleaned) < 15 or has_verdict or max_4g >= 3)
    final_txt = fallback if used_fb else cleaned
    b1_pol = classify_bullet1_polarity(final_txt)
    if obs_len_polarity == "detailed":
        pol_aligned, pol_exact = (b1_pol != "concise"), (b1_pol == "detailed")
    elif obs_len_polarity == "concise":
        pol_aligned, pol_exact = (b1_pol == "concise"), (b1_pol == "concise")
    else:
        pol_aligned, pol_exact = (b1_pol != "concise"), (b1_pol == "balanced")
    return {
        "cleaned_text": final_txt,
        "n_bullets": len(kept),
        "max_4gram_repeat": int(max_4g),
        "used_fallback": used_fb,
        "has_verdict_artifact": has_verdict,
        "bullet1_polarity": b1_pol,
        "polarity_aligned": pol_aligned,
        "polarity_exact": pol_exact,
    }


def build_distilled_judge_prompt(
    profile_text: str,
    target_row: Dict[str, Any],
    target_win_is_a: bool,
    header: str = DISTILL_HEADER_QUALITY,
    max_prompt_chars: int = 1200,
    max_response_chars: int = 1800,
) -> str:
    """Build judge user prompt consuming a distilled 4-bullet user preference profile."""
    t_resp_a = target_row["response_win"] if target_win_is_a else target_row["response_lose"]
    t_resp_b = target_row["response_lose"] if target_win_is_a else target_row["response_win"]
    return "\n".join([
        header, "",
        "=== User Preference Profile ===",
        profile_text.strip(), "",
        "=== Final item ===",
        f"User prompt: {truncate_text(target_row['prompt'], max_prompt_chars)}",
        f"[A] {truncate_text(t_resp_a, max_response_chars)}",
        f"[B] {truncate_text(t_resp_b, max_response_chars)}",
    ])


def score_ab_from_top20(
    top_ids: Sequence[int],
    top_logprobs: Sequence[float],
    a_ids: set[int],
    b_ids: set[int],
) -> Tuple[float, bool]:
    """Compute P(A | top-20 logprobs) via logsumexp over A/B token variants with top-20 tail floor."""
    a_lps = [float(lp) for tid, lp in zip(top_ids, top_logprobs) if int(tid) in a_ids]
    b_lps = [float(lp) for tid, lp in zip(top_ids, top_logprobs) if int(tid) in b_ids]
    if not a_lps and not b_lps:
        return 0.5, True
    lp_20 = float(min(top_logprobs))
    lp_a = float(logsumexp(a_lps)) if a_lps else lp_20
    lp_b = float(logsumexp(b_lps)) if b_lps else lp_20
    return float(expit(lp_a - lp_b)), False


# ==============================================================================
# 3. Streaming Safetensors Loader & Fast HF Tokenizer (Zero PyTorch/Transformers)
# ==============================================================================
class StreamingSafetensorsFile:
    """Low-RAM streaming reader for Hugging Face `.safetensors` shards."""

    def __init__(self, path: str):
        import ml_dtypes

        self._dtype_map = {
            "BF16": ml_dtypes.bfloat16,
            "F16": np.float16,
            "F32": np.float32,
            "I64": np.int64,
            "I32": np.int32,
        }
        self._fh = open(path, "rb")
        hdr_len = struct.unpack("<Q", self._fh.read(8))[0]
        self.header = json.loads(self._fh.read(hdr_len).decode("utf-8"))
        self.data_offset = 8 + hdr_len
        self.tensor_meta = {k: v for k, v in self.header.items() if k != "__metadata__"}

    def keys(self) -> List[str]:
        return list(self.tensor_meta.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        meta = self.tensor_meta[name]
        s, e = meta["data_offsets"]
        self._fh.seek(self.data_offset + s)
        return np.frombuffer(self._fh.read(e - s), dtype=self._dtype_map[meta["dtype"]]).reshape(tuple(meta["shape"])).copy()

    def close(self) -> None:
        self._fh.close()


class FastHFTokenizer:
    """Lightweight tokenizer wrapper using Rust `tokenizers` + Jinja2 chat template rendering."""

    def __init__(self, model_dir: str):
        import jinja2
        import tokenizers

        d = model_dir.rstrip("/")
        with open(f"{d}/tokenizer.json", "rb") as f:
            self._tok = tokenizers.Tokenizer.from_buffer(f.read())
        self._tok.no_padding()
        self._tok.no_truncation()
        with open(f"{d}/tokenizer_config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        eos = self.cfg.get("eos_token")
        self.eos_token = eos.get("content") if isinstance(eos, dict) else (str(eos) if eos else "<|im_end|>")
        self.eos_token_id = self._tok.token_to_id(self.eos_token) or 151645
        self.endoftext_id = self._tok.token_to_id("<|endoftext|>") or 151643
        pad = self.cfg.get("pad_token")
        pad_s = pad.get("content") if isinstance(pad, dict) else (str(pad) if pad else self.eos_token)
        self.pad_token_id = self._tok.token_to_id(pad_s) or self.endoftext_id
        self._chat_tmpl = jinja2.Environment(trim_blocks=False, lstrip_blocks=False).from_string(self.cfg["chat_template"])

    def encode_single(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def encode_batch(self, texts: Sequence[str], add_special_tokens: bool = False) -> List[List[int]]:
        return [enc.ids for enc in self._tok.encode_batch(list(texts), add_special_tokens=add_special_tokens)]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
        return self._chat_tmpl.render(
            messages=messages, add_generation_prompt=add_generation_prompt, bos_token="", eos_token=self.eos_token
        )

    def ab_token_id_sets(self) -> Tuple[set[int], set[int]]:
        """Collect single-token IDs for 'A'/' A' and 'B'/' B'."""
        a_ids, b_ids = set(), set()
        for cand, target in [("A", a_ids), (" A", a_ids), ("B", b_ids), (" B", b_ids)]:
            ids = self.encode_single(cand, add_special_tokens=False)
            if len(ids) == 1:
                target.add(int(ids[0]))
        return a_ids, b_ids


# ==============================================================================
# 4. Pure-JAX 2D DPxTP Transformer Engine (Qwen3-Embedding, Qwen2.5-7B, CompassJudger-32B)
# ==============================================================================
def build_2d_mesh(devices: Optional[Sequence[Any]] = None, target_tp: int = 1):
    import jax
    from jax.sharding import Mesh

    devs = list(jax.devices() if devices is None else devices)
    n = len(devs)
    tp = min(max(1, target_tp), n)
    while tp > 1 and (n % tp != 0):
        tp -= 1
    dp = n // tp
    return Mesh(np.array(devs).reshape(dp, tp), ("data", "model")), dp, tp


def pad_left_to_bucket(
    token_id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
    seq_buckets: Tuple[int, ...],
    batch_multiple: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    real_bs = len(token_id_lists)
    max_len = max(len(seq) for seq in token_id_lists)
    if max_len > seq_buckets[-1]:
        raise ValueError(
            f"Prompt length {max_len} exceeds largest sequence bucket {seq_buckets[-1]}; "
            "refusing to silently left-truncate the system prompt."
        )
    bucket_len = next(b for b in seq_buckets if b >= max_len)
    padded_bs = ((real_bs + batch_multiple - 1) // batch_multiple) * batch_multiple
    input_ids = np.full((padded_bs, bucket_len), pad_token_id, dtype=np.int32)
    attn_mask = np.zeros((padded_bs, bucket_len), dtype=np.int32)
    for i, seq in enumerate(token_id_lists):
        L = len(seq)
        input_ids[i, bucket_len - L :] = seq
        attn_mask[i, bucket_len - L :] = 1
    for i in range(real_bs, padded_bs):
        attn_mask[i, -1] = 1
    return input_ids, attn_mask, real_bs


def _rms_norm(x, weight, eps: float):
    import jax
    import jax.numpy as jnp

    x32 = x.astype(jnp.float32)
    return (x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)).astype(x.dtype) * weight


def _rope_cos_sin(pos_ids, head_dim: int, rope_theta: float):
    import jax.numpy as jnp

    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    freqs = pos_ids[..., None].astype(jnp.float32) * inv_freq[None, None, :]
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb)[:, :, None, :], jnp.sin(emb)[:, :, None, :]


def _apply_rope(x, cos, sin):
    import jax.numpy as jnp

    d2 = x.shape[-1] // 2
    x_rot = jnp.concatenate([-x[..., d2:], x[..., :d2]], axis=-1)
    return (x.astype(jnp.float32) * cos + x_rot.astype(jnp.float32) * sin).astype(x.dtype)


def load_hf_safetensors_sharded(model_dir: str, mesh, include_lm_head: bool = True):
    """Stream HF safetensors layer-by-layer onto a 2D JAX Mesh in bfloat16 (supports Qwen2.5 & Qwen3)."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    import ml_dtypes

    t0 = time.time()
    d = model_dir.rstrip("/")
    with open(f"{d}/config.json", "r", encoding="utf-8") as f:
        hf_cfg = json.load(f)
    st_files = sorted(glob.glob(f"{d}/*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files in {d}")

    handles, k2f = {}, {}
    try:
        for fp in st_files:
            rdr = StreamingSafetensorsFile(fp)
            handles[fp] = rdr
            for k in rdr.keys():
                k2f[k] = fp

        def _has(sk: str) -> bool:
            return (sk in k2f) or (f"model.{sk}" in k2f)

        def _get(sk: str) -> np.ndarray:
            fk = sk if sk in k2f else f"model.{sk}"
            return handles[k2f[fk]].get_tensor(fk).astype(ml_dtypes.bfloat16, copy=False)

        tp_size = mesh.shape["model"]

        def _put(arr: np.ndarray, spec):
            for ax_i, ax_n in enumerate(spec):
                if ax_n == "model" and (arr.shape[ax_i] % tp_size != 0):
                    spec = P()
                    break
            out = jax.device_put(arr, NamedSharding(mesh, spec))
            out.block_until_ready()
            del arr
            gc.collect()
            return out

        def _sput(tmpl: str, nl: int, spec):
            f0 = _get(tmpl.format(i=0))
            st = np.empty((nl, *f0.shape), dtype=ml_dtypes.bfloat16)
            st[0] = f0
            del f0
            for i in range(1, nl):
                st[i] = _get(tmpl.format(i=i))
            return _put(st, spec)

        nl = int(hf_cfg["num_hidden_layers"])
        has_bias = _has("layers.0.self_attn.q_proj.bias")
        has_qk_norm = _has("layers.0.self_attn.q_norm.weight")
        arch = {
            "num_hidden_layers": nl,
            "hidden_size": int(hf_cfg["hidden_size"]),
            "num_attention_heads": int(hf_cfg["num_attention_heads"]),
            "num_key_value_heads": int(hf_cfg["num_key_value_heads"]),
            "head_dim": int(hf_cfg.get("head_dim") or (hf_cfg["hidden_size"] // hf_cfg["num_attention_heads"])),
            "rms_norm_eps": float(hf_cfg.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(hf_cfg.get("rope_theta", 1_000_000.0)),
            "has_qkv_bias": has_bias,
            "has_qk_norm": has_qk_norm,
        }
        layers = {
            "in_norm": _sput("layers.{i}.input_layernorm.weight", nl, P(None, None)),
            "post_norm": _sput("layers.{i}.post_attention_layernorm.weight", nl, P(None, None)),
            "q_w": _sput("layers.{i}.self_attn.q_proj.weight", nl, P(None, "model", None)),
            "k_w": _sput("layers.{i}.self_attn.k_proj.weight", nl, P(None, "model", None)),
            "v_w": _sput("layers.{i}.self_attn.v_proj.weight", nl, P(None, "model", None)),
            "o_w": _sput("layers.{i}.self_attn.o_proj.weight", nl, P(None, None, "model")),
            "gate_w": _sput("layers.{i}.mlp.gate_proj.weight", nl, P(None, "model", None)),
            "up_w": _sput("layers.{i}.mlp.up_proj.weight", nl, P(None, "model", None)),
            "down_w": _sput("layers.{i}.mlp.down_proj.weight", nl, P(None, None, "model")),
        }
        if has_bias:
            layers["q_b"] = _sput("layers.{i}.self_attn.q_proj.bias", nl, P(None, "model"))
            layers["k_b"] = _sput("layers.{i}.self_attn.k_proj.bias", nl, P(None, "model"))
            layers["v_b"] = _sput("layers.{i}.self_attn.v_proj.bias", nl, P(None, "model"))
        if has_qk_norm:
            layers["q_norm"] = _sput("layers.{i}.self_attn.q_norm.weight", nl, P(None, None))
            layers["k_norm"] = _sput("layers.{i}.self_attn.k_norm.weight", nl, P(None, None))

        emb = _get("embed_tokens.weight")
        params: Dict[str, Any] = {
            "embed_tokens": _put(emb.copy(), P(None, None)),
            "final_norm": _put(_get("norm.weight"), P(None)),
            "layers": layers,
        }
        if include_lm_head:
            lm = _get("lm_head.weight") if _has("lm_head.weight") else emb
            params["lm_head"] = _put(lm, P("model", None))
        del emb
        gc.collect()
        print(f"[JAX] Loaded {os.path.basename(d)} ({nl} layers, mesh={mesh.shape}) in {time.time()-t0:.1f}s", flush=True)
        return params, arch
    finally:
        for rdr in handles.values():
            rdr.close()


def jax_transformer_prefill(params: Dict[str, Any], input_ids, attention_mask, arch_cfg: Dict[str, Any]):
    """Pure-JAX causal transformer prefill supporting GQA, RoPE, QKV bias, and Qwen3 QK-norm."""
    import jax
    import jax.numpy as jnp

    n_heads, n_kv, head_dim = arch_cfg["num_attention_heads"], arch_cfg["num_key_value_heads"], arch_cfg["head_dim"]
    eps, rope_theta = arch_cfg["rms_norm_eps"], arch_cfg["rope_theta"]
    has_bias, has_qk_norm = arch_cfg["has_qkv_bias"], arch_cfg["has_qk_norm"]

    B, T = input_ids.shape
    h = params["embed_tokens"][input_ids]
    pos_ids = jnp.clip(jnp.cumsum(attention_mask, axis=-1) - 1, min=0)
    cos, sin = _rope_cos_sin(pos_ids, head_dim, rope_theta)
    causal = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
    am = causal[None, None, :, :] & attention_mask[:, None, None, :].astype(jnp.bool_)
    am = jnp.where(jnp.any(am, axis=-1, keepdims=True), am, jnp.eye(T, dtype=jnp.bool_)[None, None, :, :])

    def _layer_step(h_in, layer):
        x = _rms_norm(h_in, layer["in_norm"], eps)
        q = jnp.einsum("bth,oh->bto", x, layer["q_w"])
        k = jnp.einsum("bth,oh->bto", x, layer["k_w"])
        v = jnp.einsum("bth,oh->bto", x, layer["v_w"])
        if has_bias:
            q = q + layer["q_b"]
            k = k + layer["k_b"]
            v = v + layer["v_b"]
        q = q.reshape(B, T, n_heads, head_dim)
        k = k.reshape(B, T, n_kv, head_dim)
        v = v.reshape(B, T, n_kv, head_dim)
        if has_qk_norm:
            q = _rms_norm(q, layer["q_norm"], eps)
            k = _rms_norm(k, layer["k_norm"], eps)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        ao = jax.nn.dot_product_attention(q, k, v, mask=am).reshape(B, T, n_heads * head_dim)
        h_mid = h_in + jnp.einsum("bto,ho->bth", ao, layer["o_w"])
        x2 = _rms_norm(h_mid, layer["post_norm"], eps)
        gate = jax.nn.silu(jnp.einsum("bth,ih->bti", x2, layer["gate_w"]))
        up = jnp.einsum("bth,ih->bti", x2, layer["up_w"])
        return h_mid + jnp.einsum("bti,hi->bth", gate * up, layer["down_w"]), None

    h, _ = jax.lax.scan(_layer_step, h, params["layers"])
    return _rms_norm(h, params["final_norm"], eps)


def build_prefill_topk_fn(arch_cfg: Dict[str, Any], top_k: int = 20):
    """JIT-compiled single-step top-K next-token logprob scorer for A/B LLM judging."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def _prefill_topk(params, input_ids, attention_mask):
        h = jax_transformer_prefill(params, input_ids, attention_mask, arch_cfg)
        logits = jnp.einsum("bh,vh->bv", h[:, -1, :], params["lm_head"]).astype(jnp.float32)
        return jax.lax.top_k(jax.nn.log_softmax(logits, axis=-1), top_k)

    return _prefill_topk


def build_kv_decode_fn(arch_cfg: Dict[str, Any], max_new_tokens: int, eos_ids: Tuple[int, ...], mesh):
    """JIT-compiled pure-JAX KV-cached greedy autoregressive generator for 7B persona distillation."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    n_heads, n_kv, head_dim = arch_cfg["num_attention_heads"], arch_cfg["num_key_value_heads"], arch_cfg["head_dim"]
    eps, rope_theta, has_bias = arch_cfg["rms_norm_eps"], arch_cfg["rope_theta"], arch_cfg["has_qkv_bias"]
    eos_arr = jnp.asarray(eos_ids, dtype=jnp.int32)
    pad_fill_id = int(eos_ids[0])
    kv_sharding = NamedSharding(mesh, P("data", None, "model", None))

    @jax.jit
    def _generate_greedy(params, input_ids, attention_mask):
        B, T_pre = input_ids.shape
        h = params["embed_tokens"][input_ids]
        pos_ids = jnp.clip(jnp.cumsum(attention_mask, axis=-1) - 1, min=0)
        cos_pre, sin_pre = _rope_cos_sin(pos_ids, head_dim, rope_theta)
        causal = jnp.tril(jnp.ones((T_pre, T_pre), dtype=jnp.bool_))
        am_pre = causal[None, None, :, :] & attention_mask[:, None, None, :].astype(jnp.bool_)
        am_pre = jnp.where(jnp.any(am_pre, axis=-1, keepdims=True), am_pre, jnp.eye(T_pre, dtype=jnp.bool_)[None, None, :, :])

        def _prefill_layer(h_in, layer):
            x = _rms_norm(h_in, layer["in_norm"], eps)
            q = jnp.einsum("bth,oh->bto", x, layer["q_w"])
            k = jnp.einsum("bth,oh->bto", x, layer["k_w"])
            v = jnp.einsum("bth,oh->bto", x, layer["v_w"])
            if has_bias:
                q = q + layer["q_b"]
                k = k + layer["k_b"]
                v = v + layer["v_b"]
            q = _apply_rope(q.reshape(B, T_pre, n_heads, head_dim), cos_pre, sin_pre)
            k = _apply_rope(k.reshape(B, T_pre, n_kv, head_dim), cos_pre, sin_pre)
            v = v.reshape(B, T_pre, n_kv, head_dim)
            ao = jax.nn.dot_product_attention(q, k, v, mask=am_pre).reshape(B, T_pre, n_heads * head_dim)
            h_mid = h_in + jnp.einsum("bto,ho->bth", ao, layer["o_w"])
            x2 = _rms_norm(h_mid, layer["post_norm"], eps)
            h_out = h_mid + jnp.einsum(
                "bti,hi->bth",
                jax.nn.silu(jnp.einsum("bth,ih->bti", x2, layer["gate_w"])) * jnp.einsum("bth,ih->bti", x2, layer["up_w"]),
                layer["down_w"],
            )
            pz = jnp.zeros((B, max_new_tokens, n_kv, head_dim), dtype=k.dtype)
            k_buf = jax.lax.with_sharding_constraint(jnp.concatenate([k, pz], axis=1), kv_sharding)
            v_buf = jax.lax.with_sharding_constraint(jnp.concatenate([v, pz], axis=1), kv_sharding)
            return h_out, (k_buf, v_buf)

        h_pre, (k_cache, v_cache) = jax.lax.scan(_prefill_layer, h, params["layers"])
        h_pre = _rms_norm(h_pre, params["final_norm"], eps)
        first_tok = jnp.argmax(jnp.einsum("bh,vh->bv", h_pre[:, -1, :], params["lm_head"]).astype(jnp.float32), axis=-1).astype(jnp.int32)
        kv_mask = jnp.concatenate([attention_mask.astype(jnp.bool_), jnp.zeros((B, max_new_tokens), dtype=jnp.bool_)], axis=1)
        next_pos = jnp.sum(attention_mask, axis=-1, dtype=jnp.int32)
        fin0 = jnp.any(first_tok[:, None] == eos_arr[None, :], axis=-1)

        def _decode_step(carry, step_idx):
            cur_tok, kc, vc, km, pos_id, fin = carry
            slot = T_pre + step_idx
            km_new = km.at[:, slot].set(True)
            h_tok = params["embed_tokens"][cur_tok[:, None]]
            cos_d, sin_d = _rope_cos_sin(pos_id[:, None], head_dim, rope_theta)
            am_d = km_new[:, None, None, :]

            def _dec_layer(h_in, layer_and_kv):
                layer, k_l, v_l = layer_and_kv
                x = _rms_norm(h_in, layer["in_norm"], eps)
                q = jnp.einsum("bth,oh->bto", x, layer["q_w"])
                k_n = jnp.einsum("bth,oh->bto", x, layer["k_w"])
                v_n = jnp.einsum("bth,oh->bto", x, layer["v_w"])
                if has_bias:
                    q = q + layer["q_b"]
                    k_n = k_n + layer["k_b"]
                    v_n = v_n + layer["v_b"]
                q = _apply_rope(q.reshape(B, 1, n_heads, head_dim), cos_d, sin_d)
                k_n = _apply_rope(k_n.reshape(B, 1, n_kv, head_dim), cos_d, sin_d)
                v_n = v_n.reshape(B, 1, n_kv, head_dim)
                k_l = jax.lax.dynamic_update_slice(k_l, k_n, (0, slot, 0, 0))
                v_l = jax.lax.dynamic_update_slice(v_l, v_n, (0, slot, 0, 0))
                ao = jax.nn.dot_product_attention(q, k_l, v_l, mask=am_d).reshape(B, 1, n_heads * head_dim)
                h_mid = h_in + jnp.einsum("bto,ho->bth", ao, layer["o_w"])
                x2 = _rms_norm(h_mid, layer["post_norm"], eps)
                h_out = h_mid + jnp.einsum(
                    "bti,hi->bth",
                    jax.nn.silu(jnp.einsum("bth,ih->bti", x2, layer["gate_w"])) * jnp.einsum("bth,ih->bti", x2, layer["up_w"]),
                    layer["down_w"],
                )
                return h_out, (k_l, v_l)

            h_dec, (kc_new, vc_new) = jax.lax.scan(_dec_layer, h_tok, (params["layers"], kc, vc))
            h_dec = _rms_norm(h_dec, params["final_norm"], eps)
            raw_next = jnp.argmax(jnp.einsum("bh,vh->bv", h_dec[:, 0, :], params["lm_head"]).astype(jnp.float32), axis=-1).astype(jnp.int32)
            next_tok = jnp.where(fin, jnp.int32(pad_fill_id), raw_next)
            fin_new = fin | jnp.any(next_tok[:, None] == eos_arr[None, :], axis=-1)
            return (next_tok, kc_new, vc_new, km_new, pos_id + 1, fin_new), next_tok

        _, rest_toks = jax.lax.scan(_decode_step, (first_tok, k_cache, v_cache, kv_mask, next_pos, fin0), jnp.arange(max_new_tokens - 1, dtype=jnp.int32))
        return jnp.concatenate([first_tok[:, None], rest_toks.T], axis=1)

    return _generate_greedy


# ============================================================================
# 5. High-Level Pure-JAX Runners (Embedder, 7B/32B Judge, 7B Distiller)
# ============================================================================
def encode_texts_qwen3_jax(
    texts: Sequence[str],
    model_dir: str,
    max_tokens: int = 1024,
    truncate_dim: int = 256,
    per_device_batch: int = 16,
    seq_buckets: Tuple[int, ...] = (256, 512, 1024),
) -> np.ndarray:
    """Compute Matryoshka 256-dim L2-normalized Qwen3-Embedding-0.6B vectors in pure JAX."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    tok = FastHFTokenizer(model_dir)
    eod_id = int(tok.endoftext_id if tok.endoftext_id is not None else tok.eos_token_id)
    mesh, dp, _ = build_2d_mesh(target_tp=1)
    params, arch = load_hf_safetensors_sharded(model_dir, mesh, include_lm_head=False)
    b_shard = NamedSharding(mesh, P("data", None))

    @jax.jit
    def _embed_step(p, ids, mask):
        h = jax_transformer_prefill(p, ids, mask, arch)
        last_h = h[:, -1, :truncate_dim].astype(jnp.float32)
        return last_h / jnp.maximum(jnp.linalg.norm(last_h, axis=-1, keepdims=True), 1e-12)

    unique_texts = list(dict.fromkeys(texts))
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    tokenized = []
    for seq in tok.encode_batch(unique_texts, add_special_tokens=True):
        if len(seq) > max_tokens:
            seq = seq[: max_tokens - 1] + [eod_id]
        elif not seq or seq[-1] != eod_id:
            seq = seq + [eod_id]
        tokenized.append(seq)

    order = sorted(range(len(unique_texts)), key=lambda i: len(tokenized[i]))
    gbs = max(dp, dp * per_device_batch)
    unique_embs = np.empty((len(unique_texts), truncate_dim), dtype=np.float32)
    for start in range(0, len(order), gbs):
        batch_ids = order[start : start + gbs]
        ids_np, mask_np, real_bs = pad_left_to_bucket([tokenized[i] for i in batch_ids], tok.pad_token_id, seq_buckets, gbs)
        embs = np.asarray(_embed_step(params, jax.device_put(ids_np, b_shard), jax.device_put(mask_np, b_shard)))[:real_bs]
        for li, oi in enumerate(batch_ids):
            unique_embs[oi] = embs[li]
    del params
    gc.collect()
    return np.stack([unique_embs[text_to_idx[t]] for t in texts], axis=0).astype(np.float64)


class JAXPreferenceJudge:
    """2D DPxTP sharded pure-JAX A/B preference judge (Qwen2.5-7B / CompassJudger-1-32B)."""

    def __init__(
        self,
        model_dir: str,
        target_tp: int = 4,
        per_dp_batch: int = 8,
        seq_buckets: Tuple[int, ...] = (1024, 2048, 4096, 8192),
        top_k: int = 20,
    ):
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.tokenizer = FastHFTokenizer(model_dir)
        self.a_ids, self.b_ids = self.tokenizer.ab_token_id_sets()
        self.mesh, self.dp, self.tp = build_2d_mesh(target_tp=target_tp)
        self.params, self.arch = load_hf_safetensors_sharded(model_dir, self.mesh, include_lm_head=True)
        self.b_shard = NamedSharding(self.mesh, P("data", None))
        self.global_bs = max(self.dp, self.dp * per_dp_batch)
        self.seq_buckets = seq_buckets
        self._step_fn = build_prefill_topk_fn(self.arch, top_k=top_k)

    def score_prompts(self, user_prompts: Sequence[str], system_prompt: str = JUDGE_SYSTEM_PROMPT) -> List[Tuple[float, bool, int]]:
        """Score a batch of judge prompts; returns list of ``(p_A, is_invalid, n_tokens)``."""
        import jax

        rendered = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": up}],
                add_generation_prompt=True,
            )
            for up in user_prompts
        ]
        seqs = self.tokenizer.encode_batch(rendered, add_special_tokens=False)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out: List[Tuple[float, bool, int]] = [(0.5, True, 0)] * len(seqs)
        for start in range(0, len(order), self.global_bs):
            b_idx = order[start : start + self.global_bs]
            ids_np, mask_np, real_bs = pad_left_to_bucket([seqs[i] for i in b_idx], self.tokenizer.pad_token_id, self.seq_buckets, self.global_bs)
            top_lps, top_ids = self._step_fn(self.params, jax.device_put(ids_np, self.b_shard), jax.device_put(mask_np, self.b_shard))
            top_lps_np, top_ids_np = np.asarray(top_lps)[:real_bs], np.asarray(top_ids)[:real_bs]
            for li, oi in enumerate(b_idx):
                p_a, inv = score_ab_from_top20(top_ids_np[li], top_lps_np[li], self.a_ids, self.b_ids)
                out[oi] = (p_a, inv, len(seqs[oi]))
        return out


class JAXPersonaDistiller:
    """Pure-JAX KV-cached greedy generator for 7B unconstrained & count-grounded persona distillation."""

    def __init__(
        self,
        model_dir: str,
        target_tp: int = 1,
        per_dp_batch: int = 8,
        max_new_tokens: int = 140,
        seq_buckets: Tuple[int, ...] = (2048, 4096),
    ):
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.tokenizer = FastHFTokenizer(model_dir)
        self.mesh, self.dp, self.tp = build_2d_mesh(target_tp=target_tp)
        self.params, self.arch = load_hf_safetensors_sharded(model_dir, self.mesh, include_lm_head=True)
        self.b_shard = NamedSharding(self.mesh, P("data", None))
        self.global_bs = max(self.dp, self.dp * per_dp_batch)
        self.seq_buckets = seq_buckets
        eos_ids = tuple(sorted({int(self.tokenizer.eos_token_id), int(self.tokenizer.endoftext_id)}))
        self._gen_fn = build_kv_decode_fn(self.arch, max_new_tokens=max_new_tokens, eos_ids=eos_ids, mesh=self.mesh)

    def distill_profiles(
        self,
        user_prompts: Sequence[str],
        system_prompt: str = GROUNDED_DISTILL_SYS_PROMPT,
    ) -> List[str]:
        """Generate 3-to-5 bullet preference profiles in pure JAX with KV-cached greedy decoding."""
        import jax

        rendered = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": up}],
                add_generation_prompt=True,
            )
            for up in user_prompts
        ]
        seqs = self.tokenizer.encode_batch(rendered, add_special_tokens=False)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        eos_set = {int(self.tokenizer.eos_token_id), int(self.tokenizer.endoftext_id)}
        out = [""] * len(seqs)
        for start in range(0, len(order), self.global_bs):
            b_idx = order[start : start + self.global_bs]
            ids_np, mask_np, real_bs = pad_left_to_bucket([seqs[i] for i in b_idx], self.tokenizer.pad_token_id, self.seq_buckets, self.global_bs)
            gen_ids = np.asarray(self._gen_fn(self.params, jax.device_put(ids_np, self.b_shard), jax.device_put(mask_np, self.b_shard)))[:real_bs]
            for li, oi in enumerate(b_idx):
                toks = []
                for tid in gen_ids[li].tolist():
                    if int(tid) in eos_set:
                        break
                    toks.append(int(tid))
                out[oi] = self.tokenizer.decode(toks, skip_special_tokens=True).strip()
        return out
