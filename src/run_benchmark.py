"""
Unified Track A & Track B Benchmark Runner for TAIR / TeReDiff.

Runs any configured method (`raw_lq`, `swinir`, `diffbir_v21`, `terediff_null`,
`terediff_official`, `caas_terediff_k5`, `caas_terediff_stable`, `ext_ocr_terediff`)
on a folder of LQ images, saving restored PNGs and per-image latency/VRAM/prompt logs.

Example:
  python src/run_benchmark.py \
      --config configs/benchmark_config.yaml \
      --dataset real_text \
      --method caas_terediff_k5 \
      --max_images 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

from src.caas_sampler import CAASConfig, caas_sample

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _safe_torch_load(path: str) -> Any:
    """Load legacy .ckpt/.pt checkpoints safely on both PyTorch <2.6 and >=2.6."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _install_pure_pytorch_testr_fallback() -> None:
    """
    If compiled CUDA extension `testr.adet._C` is unavailable (e.g. Kaggle Python 3.13 / CUDA 13),
    register a mathematically identical pure-PyTorch GPU fallback using `F.grid_sample`.
    """
    try:
        import testr.adet._C  # noqa: F401
        return
    except Exception:
        pass

    def _ms_deform_attn_forward(
        value,
        value_spatial_shapes,
        value_level_start_index,
        sampling_locations,
        attention_weights,
        im2col_step,
    ):
        N_, S_, M_, D_ = value.shape
        _, Lq_, M_, L_, P_, _ = sampling_locations.shape
        split_sizes = [int(H_ * W_) for H_, W_ in value_spatial_shapes.tolist()]
        value_list = value.split(split_sizes, dim=1)
        sampling_grids = 2.0 * sampling_locations - 1.0
        sampling_value_list = []
        for lid_, (H_, W_) in enumerate(value_spatial_shapes.tolist()):
            value_l_ = (
                value_list[lid_]
                .flatten(2)
                .transpose(1, 2)
                .reshape(N_ * M_, D_, int(H_), int(W_))
            )
            sampling_grid_l_ = (
                sampling_grids[:, :, :, lid_].transpose(1, 2).flatten(0, 1)
            )
            sampling_value_l_ = F.grid_sample(
                value_l_,
                sampling_grid_l_,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            sampling_value_list.append(sampling_value_l_)
        attn = attention_weights.transpose(1, 2).reshape(N_ * M_, 1, Lq_, L_ * P_)
        output = (
            (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attn)
            .sum(-1)
            .view(N_, M_ * D_, Lq_)
        )
        return output.transpose(1, 2).contiguous()

    shim = types.ModuleType("testr.adet._C")
    shim.ms_deform_attn_forward = _ms_deform_attn_forward
    sys.modules["testr.adet._C"] = shim
    sys.modules["adet._C"] = shim
    try:
        import testr.adet as _ta
        setattr(_ta, "_C", shim)
    except Exception:
        pass
    try:
        import adet as _a
        setattr(_a, "_C", shim)
    except Exception:
        pass
    print("[TESTR] Using pure-PyTorch GPU MSDeformAttn fallback (no C++ compilation needed).")


def list_images(folder: str) -> List[Path]:
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    files = [f for f in sorted(p.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    if not files:
        raise RuntimeError(f"No images found in {folder}")
    return files


def extract_external_ocr_texts(
    img_pil: Image.Image,
    backend: str = "easyocr",
    lang: str = "vi",
    ocr_engine: Any = None,
) -> Tuple[List[str], Any]:
    """Run an external multilingual OCR engine on an image to obtain initial prompt texts."""
    backend = backend.lower()
    if backend == "easyocr":
        if ocr_engine is None:
            import easyocr

            langs = ["vi", "en"] if lang == "vi" else ["en"]
            ocr_engine = easyocr.Reader(langs, gpu=torch.cuda.is_available())
        results = ocr_engine.readtext(np.array(img_pil))
        texts = [text.strip() for (_, text, conf) in results if conf >= 0.35 and text.strip()]
        return texts, ocr_engine

    if backend == "paddleocr":
        if ocr_engine is None:
            from paddleocr import PaddleOCR

            ocr_engine = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
        results = ocr_engine.ocr(np.array(img_pil), cls=True)
        texts: List[str] = []
        if results and results[0]:
            for line in results[0]:
                text, conf = line[1]
                if conf >= 0.45 and text.strip():
                    texts.append(text.strip())
        return texts, ocr_engine

    raise ValueError(f"Unsupported external OCR backend: {backend}")


def load_tair_models(
    method_cfg: Dict[str, Any],
    paths_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Load SwinIR, ControlLDM (DiffBIR v2.1 or TeReDiff Stage 3), Diffusion, and TESTR."""
    method_type = method_cfg["type"]
    bundle: Dict[str, Any] = {}
    if method_type == "raw_lq":
        return bundle

    # PyTorch 2.6+/2.11 removed leaked typing aliases like `torch.Tuple`, which upstream
    # `external/TAIR/terediff/sampler/edm_sampler.py:145` still references in a type hint.
    if not hasattr(torch, "Tuple"):
        torch.Tuple = Tuple

    tair_repo = Path(paths_cfg["tair_repo"]).resolve()
    for p in (tair_repo, tair_repo / "detectron2", tair_repo / "testr"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from terediff.model import ControlLDM, Diffusion, SwinIR
    from terediff.utils.common import instantiate_from_config

    val_cfg = OmegaConf.load(paths_cfg["val_config"])

    # 1. Load SwinIR cleaner (used by swinir, diffbir, and terediff)
    swinir: SwinIR = instantiate_from_config(val_cfg.model.swinir)
    sd_swin = _safe_torch_load(paths_cfg["swinir_ckpt"])
    if "state_dict" in sd_swin:
        sd_swin = sd_swin["state_dict"]
    sd_swin = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in sd_swin.items()
    }
    swinir.load_state_dict(sd_swin, strict=True)
    swinir.eval().to(device)
    bundle["swinir"] = swinir

    if method_type == "swinir":
        return bundle

    from terediff.sampler.spaced_sampler import SpacedSampler

    # 2. Load ControlLDM + SD 2.1 + DiffBIR v2.1 ControlNet
    cldm: ControlLDM = instantiate_from_config(val_cfg.model.cldm)
    sd_base = _safe_torch_load(paths_cfg["sd_ckpt"])["state_dict"]
    cldm.load_pretrained_sd(sd_base)
    cldm.load_controlnet_from_ckpt(_safe_torch_load(paths_cfg["diffbir_ckpt"]))

    # 3. Load Diffusion + SpacedSampler
    diffusion: Diffusion = instantiate_from_config(val_cfg.model.diffusion).to(device)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization, rescale_cfg=False)
    bundle["diffusion"] = diffusion
    bundle["sampler"] = sampler

    # 4. If TeReDiff, load Stage 3 weights (and TESTR if dynamic prompting is used)
    if method_type == "terediff":
        stage3_ckpt = _safe_torch_load(paths_cfg["terediff_stage3_ckpt"])
        if "cldm" in stage3_ckpt:
            missing, unexpected = cldm.load_state_dict(stage3_ckpt["cldm"], strict=False)
            print(f"[TeReDiff] Loaded cldm | missing={len(missing)}, unexpected={len(unexpected)}")

        prompt_mode = method_cfg.get("prompt_mode", "official").lower()
        if prompt_mode in ("official", "caas"):
            _install_pure_pytorch_testr_fallback()
            from testr.adet.config import get_cfg as get_testr_cfg
            from testr.adet.modeling.transformer_detector import TransformerDetector
            from terediff.dataset.utils import decode as testr_decode

            cfg_testr = get_testr_cfg()
            cfg_testr.merge_from_file(str(Path(paths_cfg["testr_config"]).resolve()))
            cfg_testr.freeze()
            detector = TransformerDetector(cfg_testr)
            if "testr" in stage3_ckpt:
                missing, unexpected = detector.load_state_dict(stage3_ckpt["testr"], strict=False)
                print(f"[TeReDiff] Loaded testr | missing={len(missing)}, unexpected={len(unexpected)}")
            detector.test_score_threshold = float(method_cfg.get("det_threshold", 0.5))
            detector.eval().to(device)
            bundle["testr"] = detector
            bundle["decode_fn"] = testr_decode

    cldm.eval().to(device)
    bundle["cldm"] = cldm
    return bundle


def run_benchmark(
    cfg_path: str,
    dataset_name: Optional[str],
    method_name: str,
    lq_dir_override: Optional[str] = None,
    out_dir_override: Optional[str] = None,
    external_prompts_json: Optional[str] = None,
    max_images: Optional[int] = None,
    seed: int = 25,
    image_size: int = 512,
    override_warmup: Optional[int] = None,
    override_interval: Optional[int] = None,
    override_style: Optional[str] = None,
) -> Path:
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    paths_cfg = cfg["paths"]

    method_map = {m["name"]: m for m in cfg["methods"]}
    if method_name not in method_map:
        raise ValueError(f"Unknown method '{method_name}'. Available: {list(method_map.keys())}")
    method_cfg = dict(method_map[method_name])

    if override_warmup is not None:
        method_cfg["warmup_steps"] = override_warmup
    if override_interval is not None:
        method_cfg["update_interval"] = override_interval
    if override_style is not None:
        method_cfg["prompt_style"] = override_style

    if lq_dir_override:
        lq_dir = lq_dir_override
        ds_tag = dataset_name or Path(lq_dir).name
        ds_lang = "vi" if "vn" in ds_tag.lower() else "en"
    else:
        assert dataset_name is not None, "Provide --dataset or --lq_dir"
        ds_cfg = cfg["datasets"][dataset_name]
        lq_dir = ds_cfg["lq_dir"]
        ds_tag = dataset_name
        ds_lang = ds_cfg.get("language", "en")

    out_dir = Path(out_dir_override or os.path.join(paths_cfg["output_root"], ds_tag, method_name))
    img_out_dir = out_dir / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    external_prompts: Dict[str, List[str]] = {}
    if external_prompts_json and Path(external_prompts_json).exists():
        with open(external_prompts_json, "r", encoding="utf-8") as f:
            external_prompts = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Benchmark] dataset={ds_tag} | method={method_name} | device={device}")

    lq_files = list_images(lq_dir)
    if max_images is not None and max_images > 0:
        lq_files = lq_files[:max_images]

    bundle = load_tair_models(method_cfg, paths_cfg, device)

    preprocess_lq = T.Compose(
        [
            T.Resize(size=(image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
        ]
    )

    gen = torch.Generator(device=device)
    ocr_engine = None
    per_image_logs: List[Dict[str, Any]] = []

    for idx, lq_path in enumerate(tqdm(lq_files, desc=f"{ds_tag}/{method_name}")):
        img_id = lq_path.stem
        lq_pil = Image.open(lq_path).convert("RGB")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        method_type = method_cfg["type"]
        extra_stats: Dict[str, Any] = {}

        if method_type == "raw_lq":
            restored_pil = lq_pil.resize((image_size, image_size), Image.BICUBIC)

        elif method_type == "swinir":
            val_lq = preprocess_lq(lq_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                val_clean = torch.clamp(bundle["swinir"](val_lq), 0.0, 1.0)
            restored_pil = TF.to_pil_image(val_clean.squeeze(0).cpu())

        else:
            # DiffBIR v2.1 or TeReDiff (null / official / caas / external_ocr)
            val_lq = preprocess_lq(lq_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                val_clean = bundle["swinir"](val_lq)
                val_cond = bundle["cldm"].prepare_condition(val_clean, [""])

                # Deterministic per-image noise so all methods share the exact same x_T
                gen.manual_seed(seed + idx)
                x_T = torch.randn(
                    (1, 4, image_size // 8, image_size // 8),
                    generator=gen,
                    device=device,
                    dtype=torch.float32,
                )

                ext_texts: List[str] = []
                prompt_mode = method_cfg.get("prompt_mode", "null").lower()
                if prompt_mode == "external_ocr":
                    if img_id in external_prompts:
                        ext_texts = external_prompts[img_id]
                    else:
                        clean_pil = TF.to_pil_image(torch.clamp(val_clean, 0.0, 1.0).squeeze(0).cpu())
                        ext_texts, ocr_engine = extract_external_ocr_texts(
                            clean_pil,
                            backend=method_cfg.get("ocr_backend", "easyocr"),
                            lang=method_cfg.get("ocr_lang", ds_lang),
                            ocr_engine=ocr_engine,
                        )

                caas_cfg = CAASConfig(
                    prompt_mode=prompt_mode,
                    prompt_style=method_cfg.get("prompt_style", "CAPTION"),
                    warmup_steps=int(method_cfg.get("warmup_steps", 10)),
                    update_interval=int(method_cfg.get("update_interval", 5)),
                    det_threshold=float(method_cfg.get("det_threshold", 0.55)),
                    char_conf_threshold=float(method_cfg.get("char_conf_threshold", 0.65)),
                    joint_threshold=float(method_cfg.get("joint_threshold", 0.45)),
                    min_word_len=int(method_cfg.get("min_word_len", 2)),
                    temporal_confirm=bool(method_cfg.get("temporal_confirm", False)),
                    cache_clip=bool(method_cfg.get("cache_clip", True)),
                    external_texts=ext_texts,
                )

                val_z, extra_stats = caas_sample(
                    sampler=bundle["sampler"],
                    model=bundle["cldm"],
                    pure_cldm=bundle["cldm"],
                    device=device,
                    steps=int(method_cfg.get("steps", 50)),
                    x_size=(1, 4, image_size // 8, image_size // 8),
                    cond=val_cond,
                    x_T=x_T,
                    caas_cfg=caas_cfg,
                    ts_model=bundle.get("testr"),
                    decode_fn=bundle.get("decode_fn"),
                )
                restored_tensor = torch.clamp((bundle["cldm"].vae_decode(val_z) + 1.0) / 2.0, 0.0, 1.0)
            restored_pil = TF.to_pil_image(restored_tensor.squeeze(0).cpu())

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        else:
            peak_vram_mb = 0.0

        elapsed = round(time.perf_counter() - t_start, 4)
        save_path = img_out_dir / f"{img_id}.png"
        restored_pil.save(save_path)

        per_image_logs.append(
            {
                "id": img_id,
                "output_path": str(save_path),
                "elapsed_sec": elapsed,
                "peak_vram_mb": peak_vram_mb,
                "ts_calls": extra_stats.get("ts_calls", 0),
                "clip_calls": extra_stats.get("clip_calls", 0),
                "ts_sec": extra_stats.get("ts_sec", 0.0),
                "clip_sec": extra_stats.get("clip_sec", 0.0),
                "final_texts": extra_stats.get("final_texts", []),
                "final_prompt": extra_stats.get("final_prompt", ""),
            }
        )

    summary = {
        "dataset": ds_tag,
        "method": method_name,
        "method_cfg": method_cfg,
        "num_images": len(per_image_logs),
        "mean_elapsed_sec": round(float(np.mean([r["elapsed_sec"] for r in per_image_logs])), 4),
        "max_peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in per_image_logs])), 1),
        "mean_ts_calls": round(float(np.mean([r["ts_calls"] for r in per_image_logs])), 2),
        "mean_clip_calls": round(float(np.mean([r["clip_calls"] for r in per_image_logs])), 2),
        "mean_ts_sec": round(float(np.mean([r["ts_sec"] for r in per_image_logs])), 4),
        "mean_clip_sec": round(float(np.mean([r["clip_sec"] for r in per_image_logs])), 4),
        "per_image": per_image_logs,
    }

    stats_path = out_dir / "run_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"[Done] {ds_tag}/{method_name}: {summary['num_images']} imgs | "
        f"{summary['mean_elapsed_sec']:.2f}s/img | "
        f"TESTR calls={summary['mean_ts_calls']} | CLIP calls={summary['mean_clip_calls']} | "
        f"VRAM={summary['max_peak_vram_mb']}MB -> {stats_path}"
    )
    return stats_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TAIR Track A/B benchmark methods.")
    parser.add_argument("--config", type=str, default="configs/benchmark_config.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--lq_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--external_prompts_json", type=str, default=None)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--update_interval", type=int, default=None)
    parser.add_argument("--prompt_style", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(
        cfg_path=args.config,
        dataset_name=args.dataset,
        method_name=args.method,
        lq_dir_override=args.lq_dir,
        out_dir_override=args.out_dir,
        external_prompts_json=args.external_prompts_json,
        max_images=args.max_images,
        seed=args.seed,
        image_size=args.image_size,
        override_warmup=args.warmup_steps,
        override_interval=args.update_interval,
        override_style=args.prompt_style,
    )


if __name__ == "__main__":
    main()
