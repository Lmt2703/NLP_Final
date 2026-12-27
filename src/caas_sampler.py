"""
CAAS-TeReDiff: Confidence-Aware & Adaptive-Step Prompting Sampler for TAIR.

Wraps the official SpacedSampler from external/TAIR without modifying upstream files.
Addresses three concrete bottlenecks observed in official TeReDiff (spaced_sampler.py):
  1. Per-step overhead: Official val_sample runs TESTR + 24-layer OpenCLIP at all 50 steps,
     even when predicted text is empty or identical to the previous step.
  2. Unfiltered early-step noise: Official val_sample only thresholds detection score (>= 0.5)
     and ignores character-level recognition probabilities (`rec_scores`), injecting noisy
     predictions from high-noise timesteps (t > 800) into cross-attention.
  3. ASCII-only internal spotter: TESTR uses 96 printable ASCII labels (CTLABELS) and drops
     Vietnamese diacritics; `external_ocr` mode enables multilingual OCR/VLM prompt guidance.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm


def format_tair_prompt(texts: Sequence[str], prompt_style: str = "CAPTION") -> str:
    """Format recognized texts into a TAIR prompt; return empty string if no text."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return ""
    quoted = [f'"{txt}"' for txt in cleaned]
    joined = ", ".join(quoted)
    style = (prompt_style or "CAPTION").upper()
    if style == "TAG":
        return joined
    return (
        f"A realistic scene where the texts {joined} "
        "appear clearly on signs, boards, buildings, or other objects."
    )


def compute_char_confidence(
    rec_ids: torch.Tensor,
    rec_probs: Optional[torch.Tensor],
    eos_index: int = 96,
) -> float:
    """Compute geometric mean of top-1 softmax probabilities over non-EOS characters."""
    if rec_probs is None:
        return 1.0
    ids_list = rec_ids.detach().cpu().tolist()
    probs_max = rec_probs.max(dim=-1).values.detach().cpu().tolist()
    log_probs: List[float] = []
    for idx, prob in zip(ids_list, probs_max):
        if idx >= eos_index:
            break
        log_probs.append(math.log(max(float(prob), 1e-8)))
    if not log_probs:
        return 0.0
    return float(math.exp(sum(log_probs) / len(log_probs)))


def filter_text_predictions(
    raw_texts: Sequence[str],
    det_scores: Sequence[float],
    char_scores: Sequence[float],
    det_threshold: float = 0.55,
    char_conf_threshold: float = 0.65,
    joint_threshold: float = 0.45,
    min_word_len: int = 2,
    prev_candidate_set: Optional[set] = None,
    temporal_confirm: bool = False,
    high_conf_bypass: float = 0.72,
) -> Tuple[List[str], List[Dict[str, Any]], set]:
    """
    Filter spotted words using joint (detection x character) confidence and optional
    2-step temporal consensus.

    Returns:
      accepted_texts: deduplicated ordered list of accepted words
      diagnostics: per-word confidence records for error analysis
      current_candidate_set: normalized words passing confidence gates at this step
    """
    accepted: List[str] = []
    seen_lower: set = set()
    current_candidates: set = set()
    diagnostics: List[Dict[str, Any]] = []

    for text, s_det, s_char in zip(raw_texts, det_scores, char_scores):
        word = text.strip()
        s_joint = float(s_det) * float(s_char)
        norm = word.lower()

        passed_conf = (
            len(word) >= min_word_len
            and s_det >= det_threshold
            and s_char >= char_conf_threshold
            and s_joint >= joint_threshold
        )

        confirmed = False
        if passed_conf:
            current_candidates.add(norm)
            if not temporal_confirm:
                confirmed = True
            elif s_joint >= high_conf_bypass:
                confirmed = True
            elif prev_candidate_set is not None and norm in prev_candidate_set:
                confirmed = True

        diagnostics.append(
            {
                "text": word,
                "det_score": round(float(s_det), 4),
                "char_conf": round(float(s_char), 4),
                "joint_score": round(s_joint, 4),
                "accepted": bool(confirmed),
            }
        )

        if confirmed and norm not in seen_lower:
            seen_lower.add(norm)
            accepted.append(word)

    return accepted, diagnostics, current_candidates


@dataclass
class CAASConfig:
    prompt_mode: str = "caas"  # "null" | "official" | "caas" | "external_ocr"
    prompt_style: str = "CAPTION"  # "CAPTION" | "TAG"
    warmup_steps: int = 10
    update_interval: int = 5
    det_threshold: float = 0.55
    char_conf_threshold: float = 0.65
    joint_threshold: float = 0.45
    min_word_len: int = 2
    temporal_confirm: bool = False
    high_conf_bypass: float = 0.72
    cache_clip: bool = True
    sticky_fallback: bool = True  # Keep last valid prompt if an intermediate step yields empty
    milestone_steps: Optional[List[int]] = None  # Optional explicit step indices (0-indexed)
    external_texts: List[str] = field(default_factory=list)


def _sync_cuda(device: Any) -> None:
    if torch.cuda.is_available() and "cuda" in str(device):
        torch.cuda.synchronize()


@torch.no_grad()
def caas_sample(
    sampler: Any,
    model: Any,
    pure_cldm: Any,
    device: Any,
    steps: int,
    x_size: Tuple[int, int, int, int],
    cond: Dict[str, torch.Tensor],
    x_T: Optional[torch.Tensor],
    caas_cfg: CAASConfig,
    ts_model: Optional[Any] = None,
    decode_fn: Optional[Any] = None,
    uncond: Optional[Dict[str, torch.Tensor]] = None,
    cfg_scale: float = 1.0,
    progress: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Unified denoising loop supporting:
      - `null`: Standard diffusion sampling with empty prompt (DiffBIR / TeReDiff-Null).
      - `official`: Exact reproduction of TeReDiff SpacedSampler.val_sample (all 50 steps).
      - `caas`: Proposed Confidence-Aware & Adaptive-Step Prompting with CLIP cache.
      - `external_ocr`: Injects externally spotted (e.g., Vietnamese OCR/VLM) texts once
        into `cond["c_txt"]`, avoiding ASCII-only TESTR degradation.
    """
    sampler.make_schedule(steps)
    sampler.to(device)

    if x_T is None:
        x_T = torch.randn(x_size, device=device, dtype=torch.float32)

    x = x_T
    timesteps = np.flip(sampler.timesteps)
    total_steps = len(sampler.timesteps)
    bs = x_size[0]
    mode = caas_cfg.prompt_mode.lower()

    if mode in ("official", "caas"):
        assert ts_model is not None and decode_fn is not None, (
            f"prompt_mode='{mode}' requires ts_model and decode_fn."
        )

    # Copy cond dict so we don't mutate caller state unexpectedly
    cond = {k: v for k, v in cond.items()}

    # Timing & profiling counters
    _sync_cuda(device)
    t_total_start = time.perf_counter()
    ts_sec = 0.0
    clip_sec = 0.0
    ts_calls = 0
    clip_calls = 0
    prompt_history: List[Dict[str, Any]] = []

    # Cache for CLIP encoding
    last_encoded_prompt: Optional[str] = ""
    last_valid_texts: List[str] = []
    prev_candidate_set: Optional[set] = None

    # Pre-encode external OCR/VLM prompt once before denoising
    if mode == "external_ocr":
        ext_prompt = format_tair_prompt(caas_cfg.external_texts, caas_cfg.prompt_style)
        if ext_prompt != "":
            _sync_cuda(device)
            t0 = time.perf_counter()
            cond["c_txt"] = pure_cldm.clip.encode([ext_prompt])
            _sync_cuda(device)
            clip_sec += time.perf_counter() - t0
            clip_calls += 1
            last_encoded_prompt = ext_prompt
        prompt_history.append(
            {
                "step": 0,
                "timestep": int(timesteps[0]),
                "pred_texts": list(caas_cfg.external_texts),
                "prompt": ext_prompt,
                "source": "external_ocr",
            }
        )

    iterator = tqdm(timesteps, total=total_steps, disable=not progress, leave=False)
    for i, current_timestep in enumerate(iterator):
        model_t = torch.full((bs,), int(current_timestep), device=device, dtype=torch.long)
        t = torch.full((bs,), total_steps - i - 1, device=device, dtype=torch.long)
        cur_cfg_scale = sampler.get_cfg_scale(cfg_scale, current_timestep)

        x, extracted_feats = sampler.p_sample(
            model,
            x,
            model_t,
            t,
            cond,
            uncond,
            cur_cfg_scale,
        )

        if mode in ("null", "external_ocr"):
            continue

        # Decide whether to run text spotting at step i
        should_spot = False
        if mode == "official":
            should_spot = True
        elif mode == "caas":
            if caas_cfg.milestone_steps is not None:
                should_spot = i in caas_cfg.milestone_steps
            elif i >= caas_cfg.warmup_steps:
                interval = max(1, int(caas_cfg.update_interval))
                should_spot = ((i - caas_cfg.warmup_steps) % interval) == 0

        if not should_spot:
            continue

        # Run TESTR text spotting on extracted U-Net decoder features
        _sync_cuda(device)
        t_ts0 = time.perf_counter()
        _, ocr_results = ts_model(extracted_feats, None, "VAL")
        _sync_cuda(device)
        ts_sec += time.perf_counter() - t_ts0
        ts_calls += 1

        results_per_img = ocr_results[0]
        raw_texts: List[str] = []
        det_scores: List[float] = []
        char_scores: List[float] = []

        has_scores = results_per_img.has("scores")
        has_rec_scores = results_per_img.has("rec_scores")

        for j in range(len(results_per_img.polygons)):
            rec_ids = results_per_img.recs[j]
            word = decode_fn(rec_ids)
            raw_texts.append(word)
            det_scores.append(
                float(results_per_img.scores[j].item()) if has_scores else 1.0
            )
            char_scores.append(
                compute_char_confidence(
                    rec_ids,
                    results_per_img.rec_scores[j] if has_rec_scores else None,
                )
            )

        if mode == "official":
            # Exact official behavior (including formatting & unconditional CLIP encode)
            caption = [f'"{txt}"' for txt in raw_texts]
            if caas_cfg.prompt_style.upper() == "CAPTION":
                pred_prompt = (
                    f"A realistic scene where the texts {', '.join(caption) } "
                    "appear clearly on signs, boards, buildings, or other objects."
                )
            else:
                pred_prompt = f"{', '.join(caption)}"

            _sync_cuda(device)
            t_c0 = time.perf_counter()
            cond["c_txt"] = pure_cldm.clip.encode(pred_prompt)
            _sync_cuda(device)
            clip_sec += time.perf_counter() - t_c0
            clip_calls += 1

            prompt_history.append(
                {
                    "step": i,
                    "timestep": int(current_timestep),
                    "pred_texts": raw_texts,
                    "prompt": pred_prompt,
                }
            )
            continue

        # mode == "caas": Joint confidence gating + optional temporal consensus + CLIP cache
        accepted_texts, diag, current_candidates = filter_text_predictions(
            raw_texts=raw_texts,
            det_scores=det_scores,
            char_scores=char_scores,
            det_threshold=caas_cfg.det_threshold,
            char_conf_threshold=caas_cfg.char_conf_threshold,
            joint_threshold=caas_cfg.joint_threshold,
            min_word_len=caas_cfg.min_word_len,
            prev_candidate_set=prev_candidate_set,
            temporal_confirm=caas_cfg.temporal_confirm,
            high_conf_bypass=caas_cfg.high_conf_bypass,
        )
        prev_candidate_set = current_candidates

        if accepted_texts:
            last_valid_texts = accepted_texts
        elif caas_cfg.sticky_fallback and last_valid_texts:
            accepted_texts = last_valid_texts

        pred_prompt = format_tair_prompt(accepted_texts, caas_cfg.prompt_style)

        needs_encode = (not caas_cfg.cache_clip) or (pred_prompt != last_encoded_prompt)
        if needs_encode:
            _sync_cuda(device)
            t_c0 = time.perf_counter()
            cond["c_txt"] = pure_cldm.clip.encode([pred_prompt])
            _sync_cuda(device)
            clip_sec += time.perf_counter() - t_c0
            clip_calls += 1
            last_encoded_prompt = pred_prompt

        prompt_history.append(
            {
                "step": i,
                "timestep": int(current_timestep),
                "raw_texts": raw_texts,
                "pred_texts": accepted_texts,
                "diagnostics": diag,
                "prompt": pred_prompt,
                "reencoded_clip": needs_encode,
            }
        )

    _sync_cuda(device)
    total_sec = time.perf_counter() - t_total_start

    stats = {
        "prompt_mode": mode,
        "steps": steps,
        "total_sec": round(total_sec, 4),
        "ts_sec": round(ts_sec, 4),
        "clip_sec": round(clip_sec, 4),
        "diffusion_sec": round(max(0.0, total_sec - ts_sec - clip_sec), 4),
        "ts_calls": ts_calls,
        "clip_calls": clip_calls,
        "final_texts": prompt_history[-1]["pred_texts"] if prompt_history else [],
        "final_prompt": prompt_history[-1]["prompt"] if prompt_history else "",
        "prompt_history": prompt_history,
    }
    return x, stats
