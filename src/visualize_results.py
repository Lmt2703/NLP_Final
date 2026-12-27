"""
Qualitative Comparison & Zoom-In Error Analysis Grid Generator for ACL Short Paper.

Produces publication-ready side-by-side comparison panels:
  Top row: Full-scene images with a red zoom box indicating the target text region.
  Bottom row: Magnified text-region crops + optional OCR readout labels.

Example:
  python src/visualize_results.py \
      --outputs_root outputs/real_text \
      --methods raw_lq swinir diffbir_v21 terediff_official caas_terediff_k5 \
      --hq_dir data/real_text/HQ \
      --image_id img_001 \
      --crop_box 80 140 420 260 \
      --out_path report/figures/qualitative_real_text.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _find_image(folder: Path, stem: str) -> Optional[Path]:
    for base in (folder / "images", folder):
        if not base.exists():
            continue
        for ext in IMAGE_EXTS:
            cand = base / f"{stem}{ext}"
            if cand.exists():
                return cand
    return None


def make_comparison_figure(
    columns: List[Tuple[str, Image.Image]],
    crop_box: Tuple[int, int, int, int],
    out_path: Path,
    tile_size: int = 256,
    zoom_height: int = 128,
    ocr_labels: Optional[Dict[str, str]] = None,
) -> Path:
    n = len(columns)
    pad = 10
    header_h = 34
    footer_h = 32 if ocr_labels else 8

    total_w = n * tile_size + (n + 1) * pad
    total_h = header_h + tile_size + pad + zoom_height + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(18)
    font_ocr = _load_font(14)

    x1, y1, x2, y2 = crop_box

    for idx, (label, img) in enumerate(columns):
        img_512 = img.convert("RGB").resize((512, 512), Image.BICUBIC)
        col_x = pad + idx * (tile_size + pad)

        # Header title
        draw.text((col_x + tile_size // 2, header_h // 2), label, fill=(20, 20, 20), font=font_title, anchor="mm")

        # Full-scene thumbnail with red ROI box
        thumb = img_512.resize((tile_size, tile_size), Image.BICUBIC)
        tdraw = ImageDraw.Draw(thumb)
        scale = tile_size / 512.0
        tdraw.rectangle(
            [int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)],
            outline=(230, 35, 35),
            width=3,
        )
        canvas.paste(thumb, (col_x, header_h))

        # Magnified text crop
        crop = img_512.crop((x1, y1, x2, y2)).resize((tile_size, zoom_height), Image.BICUBIC)
        cdraw = ImageDraw.Draw(crop)
        cdraw.rectangle([0, 0, tile_size - 1, zoom_height - 1], outline=(230, 35, 35), width=3)
        canvas.paste(crop, (col_x, header_h + tile_size + pad))

        # Optional OCR readout underneath
        if ocr_labels and label in ocr_labels:
            draw.text(
                (col_x + tile_size // 2, header_h + tile_size + pad + zoom_height + 16),
                ocr_labels[label],
                fill=(40, 40, 40),
                font=font_ocr,
                anchor="mm",
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[Visualizer] Saved comparison grid -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create side-by-side zoom-in comparison figure.")
    parser.add_argument("--outputs_root", type=str, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--hq_dir", type=str, default=None)
    parser.add_argument("--image_id", type=str, required=True)
    parser.add_argument("--crop_box", nargs=4, type=int, default=[64, 150, 448, 340], metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--out_path", type=str, required=True)
    args = parser.parse_args()

    pretty_names = {
        "raw_lq": "LQ Input",
        "swinir": "SwinIR",
        "diffbir_v21": "DiffBIR v2.1",
        "terediff_null": "TeReDiff (Null)",
        "terediff_official": "TeReDiff (Official)",
        "caas_terediff_k5": "CAAS-TeReDiff (Ours)",
        "caas_terediff_stable": "CAAS+Stable (Ours)",
        "ext_ocr_terediff": "Ext-OCR-TeReDiff",
    }

    root = Path(args.outputs_root)
    columns: List[Tuple[str, Image.Image]] = []
    for m in args.methods:
        img_path = _find_image(root / m, args.image_id)
        if img_path is None:
            print(f"[Warn] Image '{args.image_id}' not found for method '{m}'")
            continue
        columns.append((pretty_names.get(m, m), Image.open(img_path)))

    if args.hq_dir:
        hq_path = _find_image(Path(args.hq_dir), args.image_id)
        if hq_path is not None:
            columns.append(("HQ (GT)", Image.open(hq_path)))

    if not columns:
        raise RuntimeError("No images could be loaded for visualization.")

    make_comparison_figure(
        columns=columns,
        crop_box=tuple(args.crop_box),
        out_path=Path(args.out_path),
    )


if __name__ == "__main__":
    main()
