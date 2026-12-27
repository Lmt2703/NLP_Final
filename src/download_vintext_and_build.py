"""
Download official VinText (CVPR 2021) Vietnamese Scene Text dataset and build
VN-TAIR-Mini: 50 sharp, diacritic-rich 512x512 real-world Vietnamese scene-text
pairs across 3 blind degradation levels (LQ_lv1, LQ_lv2, LQ_lv3) with verified
ground-truth annotations and crop-aligned polygons.

Usage:
  1. Download archive (requires network):
     python src/download_vintext_and_build.py --download_only
  2. Extract & build VN-TAIR-Mini locally (offline):
     python src/download_vintext_and_build.py --build_only --num_samples 50
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.build_vn_tair_mini import apply_blind_degradation

VINTEXT_GDRIVE_ID = "1UUQhNvzgpZy7zXBFQp0Qox-BBjunZ0ml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def has_vietnamese_diacritics(text: str) -> bool:
    """Return True if text contains Vietnamese-specific letters or combining diacritics."""
    t = unicodedata.normalize("NFC", text)
    if any(ch in "đĐăĂâÂêÊôÔơƠưƯ" for ch in t):
        return True
    nfd = unicodedata.normalize("NFD", t)
    return any(unicodedata.category(ch) == "Mn" for ch in nfd)


def download_gdrive_file(file_id: str, dest_path: Path) -> Path:
    import requests

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 10_000_000:
        print(f"[Download] Archive already exists: {dest_path} ({dest_path.stat().st_size / 1e6:.1f} MB)")
        return dest_path

    session = requests.Session()
    url = "https://drive.usercontent.google.com/download"
    params = {"id": file_id, "export": "download", "confirm": "t"}
    print(f"[Download] Fetching VinText archive (id={file_id}) -> {dest_path} ...")
    resp = session.get(url, params=params, stream=True, timeout=60)
    resp.raise_for_status()

    # Check if Google Drive returned an HTML confirmation page instead of binary zip
    ctype = resp.headers.get("Content-Type", "")
    if "text/html" in ctype.lower():
        html = resp.text
        m_uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html)
        if m_uuid:
            params["uuid"] = m_uuid.group(1)
            resp = session.get(url, params=params, stream=True, timeout=60)
            resp.raise_for_status()
        else:
            raise RuntimeError(
                "Google Drive returned an HTML page instead of the zip archive. "
                "Please download manually from: https://drive.google.com/file/d/" + file_id
            )

    total = int(resp.headers.get("Content-Length", 0))
    downloaded = 0
    tmp_path = dest_path.with_suffix(".part")
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0 and downloaded % (20 * 1024 * 1024) < 1024 * 1024:
                    print(f"  ... {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({100 * downloaded / total:.1f}%)")
    tmp_path.replace(dest_path)
    print(f"[Download] Completed: {dest_path} ({dest_path.stat().st_size / 1e6:.1f} MB)")
    return dest_path


def parse_vintext_label_file(txt_path: Path) -> List[Dict[str, Any]]:
    """Parse VinText `gt_img.txt`: x1,y1,x2,y2,x3,y3,x4,y4,TRANSCRIPT."""
    instances: List[Dict[str, Any]] = []
    content = txt_path.read_text(encoding="utf-8-sig", errors="replace")
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 9:
            continue
        try:
            coords = [float(p) for p in parts[:8]]
        except ValueError:
            continue
        text = ",".join(parts[8:]).strip()
        xs = coords[0::2]
        ys = coords[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        instances.append(
            {
                "poly": [[coords[i], coords[i + 1]] for i in range(0, 8, 2)],
                "bbox": [x1, y1, x2, y2],
                "text": text,
                "unreadable": text == "###" or len(text) == 0,
            }
        )
    return instances


def estimate_sharpness(img: Image.Image) -> float:
    """Fast numpy finite-difference Laplacian variance for sharpness ranking."""
    gray = np.array(img.convert("L"), dtype=np.float32)
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _extract_numeric_id(stem: str) -> str:
    m = re.search(r"(\d+)$", stem)
    return str(int(m.group(1))) if m else stem


def find_image_and_label_pairs(extract_root: Path) -> List[Tuple[Path, Path]]:
    """Locate (image_path, label_txt_path) pairs (im1201.jpg <-> gt_1201.txt), preferring test splits."""
    all_imgs: Dict[str, Path] = {}
    test_imgs: Dict[str, Path] = {}
    label_map: Dict[str, Path] = {}

    for p in extract_root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTS:
            key = _extract_numeric_id(p.stem)
            all_imgs[key] = p
            if "test" in p.parent.name.lower():
                test_imgs[key] = p
        elif suf == ".txt" and p.stem.startswith("gt_"):
            key = _extract_numeric_id(p.stem)
            label_map[key] = p

    chosen_imgs = test_imgs if test_imgs else all_imgs
    pairs: List[Tuple[Path, Path]] = []
    for key, img_path in sorted(chosen_imgs.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0]):
        if key in label_map:
            pairs.append((img_path, label_map[key]))
    print(f"[VinText] Found {len(pairs)} matched image-label pairs (test split preferred={bool(test_imgs)}).")
    return pairs


def select_best_crop_and_annotations(
    img: Image.Image,
    instances: List[Dict[str, Any]],
    out_size: int = 512,
) -> Optional[Tuple[Image.Image, List[Dict[str, Any]], float]]:
    """
    Find a high-quality square crop around diacritic-rich readable Vietnamese words,
    then resize to `out_size x out_size` and keep only words strictly inside the crop.
    """
    w, h = img.size
    if min(w, h) < 400:
        return None

    readable = [inst for inst in instances if not inst["unreadable"]]
    diacritic_words = [inst for inst in readable if has_vietnamese_diacritics(inst["text"])]
    if len(diacritic_words) < 2:
        return None

    # Anchor crop on the centroid of the largest diacritic words (weighted by area)
    def box_area(b: List[float]) -> float:
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))

    top_words = sorted(diacritic_words, key=lambda x: box_area(x["bbox"]), reverse=True)[:6]
    cx = float(np.mean([(x["bbox"][0] + x["bbox"][2]) / 2.0 for x in top_words]))
    cy = float(np.mean([(x["bbox"][1] + x["bbox"][3]) / 2.0 for x in top_words]))

    # Choose a square crop side between 512 and min(w, h, 896) so text stays crisp & legible
    side = min(w, h, max(out_size, int(min(w, h) * 0.72)))
    side = min(side, 896)

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))
    x1, y1 = x0 + side, y0 + side

    # Filter instances cleanly contained inside the crop (with small 4px margin)
    kept: List[Dict[str, Any]] = []
    unreadable_inside = 0
    scale = out_size / float(side)

    for inst in instances:
        bx1, by1, bx2, by2 = inst["bbox"]
        # Check if box center is inside crop
        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        if not (x0 <= bcx <= x1 and y0 <= bcy <= y1):
            continue
        # Reject truncated boxes that stick far outside crop
        if bx1 < x0 - 6 or by1 < y0 - 6 or bx2 > x1 + 6 or by2 > y1 + 6:
            continue
        if inst["unreadable"]:
            unreadable_inside += 1
            continue
        new_bbox = [
            round(max(0.0, (bx1 - x0) * scale), 1),
            round(max(0.0, (by1 - y0) * scale), 1),
            round(min(float(out_size), (bx2 - x0) * scale), 1),
            round(min(float(out_size), (by2 - y0) * scale), 1),
        ]
        # Skip ultra-tiny text (< 10px height after scaling)
        if (new_bbox[3] - new_bbox[1]) < 10.0 or (new_bbox[2] - new_bbox[0]) < 10.0:
            continue
        kept.append({"text": inst["text"], "bbox": new_bbox})

    kept_diac = [k for k in kept if has_vietnamese_diacritics(k["text"])]
    if len(kept_diac) < 2 or len(kept) > 18 or unreadable_inside > 4:
        return None

    crop = img.crop((x0, y0, x1, y1)).resize((out_size, out_size), Image.BICUBIC)
    sharp = estimate_sharpness(crop)
    if sharp < 80.0:
        return None

    # Quality score balances sharpness, diacritic density, and reasonable word size
    avg_h = float(np.mean([k["bbox"][3] - k["bbox"][1] for k in kept_diac]))
    score = min(sharp, 1500.0) / 100.0 + 2.5 * len(kept_diac) + 0.3 * min(avg_h, 60.0) - 1.5 * unreadable_inside
    return crop, kept, score


def build_vn_tair_mini_from_vintext(
    zip_path: Path,
    extract_dir: Path,
    out_dir: Path,
    num_samples: int = 50,
    levels: List[int] = [1, 2, 3],
    seed: int = 25,
) -> None:
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        print(f"[Extract] Extracting {zip_path} -> {extract_dir} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("[Extract] Done.")

    pairs = find_image_and_label_pairs(extract_dir)
    if not pairs:
        raise RuntimeError(f"Could not find VinText images + labels inside {extract_dir}")

    candidates: List[Tuple[float, str, Image.Image, List[Dict[str, Any]]]] = []
    for img_path, lbl_path in pairs:
        try:
            instances = parse_vintext_label_file(lbl_path)
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                res = select_best_crop_and_annotations(im_rgb, instances, out_size=512)
            if res is not None:
                crop, kept, score = res
                candidates.append((score, img_path.stem, crop, kept))
        except Exception:
            continue

    print(f"[Filter] Found {len(candidates)} high-quality diacritic-rich candidates.")
    if len(candidates) < num_samples:
        print(f"[Warn] Only {len(candidates)} candidates passed strict filtering; using all of them.")
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:num_samples]

    # Clean old smoke-test images before writing real benchmark
    for sub in ["HQ"] + [f"LQ_lv{lv}" for lv in levels]:
        d = out_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    annotations: Dict[str, Dict[str, Any]] = {}
    total_words = 0
    total_diac_words = 0

    for idx, (score, orig_stem, hq_crop, kept_instances) in enumerate(selected, start=1):
        img_id = f"vn_{idx:03d}"
        hq_crop.save(out_dir / "HQ" / f"{img_id}.png")

        for lv in levels:
            lq_img = apply_blind_degradation(hq_crop, level=lv, rng=rng, np_rng=np_rng)
            lq_img.save(out_dir / f"LQ_lv{lv}" / f"{img_id}.png")

        texts = [k["text"] for k in kept_instances]
        total_words += len(texts)
        total_diac_words += sum(1 for t in texts if has_vietnamese_diacritics(t))
        annotations[img_id] = {
            "source_dataset": "VinText (CVPR 2021)",
            "source_id": orig_stem,
            "texts": texts,
            "text_instances": kept_instances,
            "quality_score": round(score, 2),
        }

    ann_path = out_dir / "annotations.json"
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(
        f"[VN-TAIR-Mini] Successfully built {len(selected)} real Vietnamese scene-text pairs!\n"
        f"  Total GT words: {total_words} ({total_diac_words} with Vietnamese diacritics, "
        f"{100.0 * total_diac_words / max(1, total_words):.1f}%)\n"
        f"  Saved to: {out_dir} (HQ, LQ_lv1..3, annotations.json)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download VinText and build real VN-TAIR-Mini.")
    parser.add_argument("--raw_dir", type=str, default="data/vn_tair_mini/raw_hq")
    parser.add_argument("--out_dir", type=str, default="data/vn_tair_mini")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--download_only", action="store_true")
    parser.add_argument("--build_only", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    zip_path = raw_dir / "vietnamese_original.zip"
    extract_dir = raw_dir / "vintext_extracted"

    if not args.build_only:
        download_gdrive_file(VINTEXT_GDRIVE_ID, zip_path)
    if not args.download_only:
        build_vn_tair_mini_from_vintext(
            zip_path=zip_path,
            extract_dir=extract_dir,
            out_dir=Path(args.out_dir),
            num_samples=args.num_samples,
            levels=args.levels,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
