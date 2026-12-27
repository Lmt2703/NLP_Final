"""
VN-TAIR-Mini Dataset Builder — Pilot Vietnamese Scene Text Restoration Benchmark.

Features:
  1. Converts raw HQ Vietnamese scene images (`raw_hq/`) into 512x512 HQ crops (`HQ/`).
  2. Synthesizes 3 severity levels of blind degradation (`LQ_lv1`, `LQ_lv2`, `LQ_lv3`)
     mirroring the Real-ESRGAN degradation factors used in SA-Text (blur, downscale,
     sensor noise, JPEG compression).
  3. Generates `annotations.json` (or `annotations_template.json` with optional `--auto_ocr`).
  4. Includes `--create_synthetic_smoke` to generate 6 realistic Vietnamese signage
     smoke-test images locally for immediate end-to-end pipeline verification.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# 3 degradation severity profiles modeled after SA-Text Levels 1-3
DEGRADATION_LEVELS: Dict[int, Dict[str, Tuple[float, float]]] = {
    1: {  # Mild
        "blur_radius": (0.8, 1.4),
        "downscale": (0.45, 0.65),
        "noise_sigma": (3.0, 7.0),
        "jpeg_quality": (55, 75),
    },
    2: {  # Moderate
        "blur_radius": (1.5, 2.3),
        "downscale": (0.28, 0.42),
        "noise_sigma": (8.0, 14.0),
        "jpeg_quality": (32, 50),
    },
    3: {  # Severe
        "blur_radius": (2.4, 3.4),
        "downscale": (0.18, 0.28),
        "noise_sigma": (14.0, 22.0),
        "jpeg_quality": (18, 32),
    },
}


def center_crop_resize(img: Image.Image, size: int = 512) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.BICUBIC)


def apply_blind_degradation(
    hq_img: Image.Image,
    level: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Image.Image:
    cfg = DEGRADATION_LEVELS[level]
    w, h = hq_img.size

    # 1. Optical / Gaussian blur
    blur_r = rng.uniform(*cfg["blur_radius"])
    img = hq_img.filter(ImageFilter.GaussianBlur(radius=blur_r))

    # 2. Resolution downsampling + bicubic/bilinear resize
    scale = rng.uniform(*cfg["downscale"])
    lw, lh = max(32, int(w * scale)), max(32, int(h * scale))
    resample_down = rng.choice([Image.BILINEAR, Image.BICUBIC])
    img = img.resize((lw, lh), resample_down)

    # 3. Additive Gaussian sensor noise
    sigma = rng.uniform(*cfg["noise_sigma"])
    arr = np.array(img, dtype=np.float32)
    noise = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    # 4. JPEG compression artifacts
    q = int(rng.uniform(*cfg["jpeg_quality"]))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    # 5. Upsample back to 512x512 (consistent with SA-Text-test / val.py input)
    return img.resize((w, h), Image.BICUBIC)


def _find_vietnamese_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def create_synthetic_vietnamese_smoke(out_dir: Path, levels: List[int], seed: int = 25) -> None:
    """Create 6 Vietnamese storefront/signage smoke-test samples to verify pipeline locally."""
    samples = [
        ("vn_smoke_001", ["PHỞ BÒ HÀ NỘI", "ĐẶC BIỆT GIA TRUYỀN"], (165, 28, 28), (255, 240, 120), "storefront"),
        ("vn_smoke_002", ["CẤM ĐỖ XE", "NGÀY CHẴN"], (20, 65, 145), (255, 255, 255), "traffic_sign"),
        ("vn_smoke_003", ["NHÀ THUỐC", "ĐỨC THỊNH"], (18, 115, 72), (255, 255, 255), "pharmacy"),
        ("vn_smoke_004", ["CƠM TẤM", "SƯỜN BÌ CHẢ"], (210, 115, 20), (255, 255, 255), "storefront"),
        ("vn_smoke_005", ["ĐƯỜNG NGUYỄN", "VĂN CỪ - Q.5"], (25, 85, 165), (255, 255, 255), "street_sign"),
        ("vn_smoke_006", ["TRƯỜNG ĐẠI HỌC", "KHOA HỌC TỰ NHIÊN"], (28, 52, 110), (255, 220, 90), "institution"),
    ]

    hq_dir = out_dir / "HQ"
    hq_dir.mkdir(parents=True, exist_ok=True)
    for lv in levels:
        (out_dir / f"LQ_lv{lv}").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    annotations: Dict[str, Dict] = {}

    font_lg = _find_vietnamese_font(44)
    font_sm = _find_vietnamese_font(30)

    for img_id, lines, bg_rgb, fg_rgb, cat in samples:
        # Render a stylized street-sign scene with subtle background texture
        bg = np_rng.integers(210, 235, size=(512, 512, 3), dtype=np.uint8)
        img = Image.fromarray(bg)
        draw = ImageDraw.Draw(img)

        # Signboard rectangle with border
        draw.rounded_rectangle([36, 130, 476, 382], radius=18, fill=bg_rgb, outline=(245, 245, 245), width=6)
        draw.text((256, 215), lines[0], fill=fg_rgb, font=font_lg, anchor="mm")
        draw.text((256, 295), lines[1], fill=(255, 255, 255), font=font_sm, anchor="mm")

        hq_path = hq_dir / f"{img_id}.png"
        img.save(hq_path)

        for lv in levels:
            lq_img = apply_blind_degradation(img, level=lv, rng=rng, np_rng=np_rng)
            lq_img.save(out_dir / f"LQ_lv{lv}" / f"{img_id}.png")

        annotations[img_id] = {"texts": lines, "category": cat, "synthetic_smoke": True}

    ann_path = out_dir / "annotations.json"
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"[VN-TAIR-Mini] Created {len(samples)} synthetic Vietnamese smoke samples in {out_dir}")


def build_from_raw(
    raw_dir: Path,
    out_dir: Path,
    levels: List[int],
    size: int = 512,
    seed: int = 25,
    auto_ocr: bool = False,
) -> None:
    files = [f for f in sorted(raw_dir.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    if not files:
        raise RuntimeError(f"No raw HQ images found in {raw_dir}")

    hq_dir = out_dir / "HQ"
    hq_dir.mkdir(parents=True, exist_ok=True)
    for lv in levels:
        (out_dir / f"LQ_lv{lv}").mkdir(parents=True, exist_ok=True)

    ocr_reader = None
    if auto_ocr:
        import easyocr
        import torch

        ocr_reader = easyocr.Reader(["vi", "en"], gpu=torch.cuda.is_available())

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    annotations: Dict[str, Dict] = {}

    for idx, fpath in enumerate(files, start=1):
        img_id = f"vn_{idx:03d}"
        hq_img = center_crop_resize(Image.open(fpath).convert("RGB"), size=size)
        hq_img.save(hq_dir / f"{img_id}.png")

        for lv in levels:
            lq_img = apply_blind_degradation(hq_img, level=lv, rng=rng, np_rng=np_rng)
            lq_img.save(out_dir / f"LQ_lv{lv}" / f"{img_id}.png")

        draft_texts: List[str] = []
        if ocr_reader is not None:
            res = ocr_reader.readtext(np.array(hq_img))
            draft_texts = [t.strip() for (_, t, c) in res if c >= 0.35 and t.strip()]

        annotations[img_id] = {
            "source_file": fpath.name,
            "texts": draft_texts,
            "category": "scene_text",
            "verified": False,
        }

    ann_path = out_dir / ("annotations_draft.json" if auto_ocr else "annotations_template.json")
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"[VN-TAIR-Mini] Processed {len(files)} images -> {out_dir}")
    print(f"[VN-TAIR-Mini] Review & rename {ann_path.name} -> annotations.json after verifying text labels.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VN-TAIR-Mini Vietnamese benchmark.")
    parser.add_argument("--raw_dir", type=str, default=None, help="Folder of raw HQ Vietnamese images")
    parser.add_argument("--out_dir", type=str, default="data/vn_tair_mini")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--auto_ocr", action="store_true", help="Pre-fill Vietnamese annotations via EasyOCR")
    parser.add_argument(
        "--create_synthetic_smoke",
        action="store_true",
        help="Generate 6 synthetic Vietnamese signage samples for pipeline verification",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.create_synthetic_smoke:
        create_synthetic_vietnamese_smoke(out_dir, levels=args.levels, seed=args.seed)
    else:
        assert args.raw_dir is not None, "Provide --raw_dir or --create_synthetic_smoke"
        build_from_raw(
            raw_dir=Path(args.raw_dir),
            out_dir=out_dir,
            levels=args.levels,
            size=args.size,
            seed=args.seed,
            auto_ocr=args.auto_ocr,
        )


if __name__ == "__main__":
    main()
