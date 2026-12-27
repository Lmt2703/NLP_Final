"""
Unified Evaluation Suite for TAIR / TeReDiff Final Project.

Computes:
  1. Text Fidelity:
     - Word-level Precision / Recall / F1 (exact case-insensitive match)
     - Character Error Rate (CER, lower is better)
     - 1 - Normalized Edit Distance (NED, higher is better)
     - Vietnamese Diacritic Retention Rate (for Vietnamese text: base-Latin matches that also keep exact diacritics)
  2. Image Quality (via pyiqa when available, with pure-numpy PSNR/SSIM fallback):
     - Reference: PSNR, SSIM, LPIPS, DISTS
     - No-Reference: NIQE, MUSIQ, MANIQA, CLIPIQA
  3. Efficiency (merged from run_stats.json):
     - Latency (sec/image), Peak VRAM (MB), TESTR calls, CLIP calls
  4. Exports:
     - metrics_summary.json, per_image_metrics.csv, Markdown table, and ACL LaTeX booktabs table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def normalize_text(text: str, keep_diacritics: bool = True) -> str:
    text = unicodedata.normalize("NFC", text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    if not keep_diacritics:
        text = text.replace("đ", "d")
        nfd = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return text


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(gt: str, pred: str) -> float:
    denom = max(len(gt), len(pred))
    if denom == 0:
        return 1.0
    return max(0.0, 1.0 - levenshtein_distance(gt, pred) / denom)


def tokenize_words(texts: Sequence[str], keep_diacritics: bool = True) -> List[str]:
    words: List[str] = []
    for t in texts:
        norm = normalize_text(t, keep_diacritics=keep_diacritics)
        for tok in norm.split():
            tok_clean = re.sub(r"^[^\w]+|[^\w]+$", "", tok, flags=re.UNICODE)
            if tok_clean:
                words.append(tok_clean)
    return words


def evaluate_text_pair(
    gt_texts: Sequence[str],
    pred_texts: Sequence[str],
    language: str = "en",
) -> Dict[str, float]:
    """
    Match predicted words to GT words greedily by highest NED similarity to compute
    Word P/R/F1, CER, NED, and (for Vietnamese) Diacritic Retention Rate.
    """
    gt_words = tokenize_words(gt_texts, keep_diacritics=True)
    pred_words = tokenize_words(pred_texts, keep_diacritics=True)

    if not gt_words:
        return {
            "word_precision": 1.0 if not pred_words else 0.0,
            "word_recall": 1.0,
            "word_f1": 1.0 if not pred_words else 0.0,
            "cer": 0.0 if not pred_words else 1.0,
            "ned": 1.0 if not pred_words else 0.0,
            "diacritic_retention": 1.0,
        }

    # Greedy 1-to-1 matching by normalized edit similarity
    used_pred: set = set()
    exact_matches = 0
    base_matches = 0
    diacritic_preserved = 0
    total_ned = 0.0
    total_edit = 0
    total_gt_chars = sum(len(w) for w in gt_words)

    for gw in gt_words:
        best_j = -1
        best_sim = -1.0
        for j, pw in enumerate(pred_words):
            if j in used_pred:
                continue
            sim = normalized_edit_similarity(gw, pw)
            if sim > best_sim:
                best_sim = sim
                best_j = j

        if best_j >= 0 and best_sim > 0.0:
            used_pred.add(best_j)
            pw = pred_words[best_j]
            total_ned += best_sim
            total_edit += levenshtein_distance(gw, pw)
            if gw == pw:
                exact_matches += 1
            if normalize_text(gw, keep_diacritics=False) == normalize_text(pw, keep_diacritics=False):
                base_matches += 1
                if gw == pw:
                    diacritic_preserved += 1
        else:
            total_edit += len(gw)

    precision = exact_matches / len(pred_words) if pred_words else 0.0
    recall = exact_matches / len(gt_words)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    cer = total_edit / max(1, total_gt_chars)
    ned = total_ned / len(gt_words)
    diacritic_ret = (diacritic_preserved / base_matches) if base_matches > 0 else 0.0

    return {
        "word_precision": precision,
        "word_recall": recall,
        "word_f1": f1,
        "cer": cer,
        "ned": ned,
        "diacritic_retention": diacritic_ret if language == "vi" else 1.0,
    }


def load_annotations(ann_json: Optional[str]) -> Dict[str, List[str]]:
    """
    Supports both:
      1. Official SA-Text / Real-Text format:
         {"img_id": {"0": {"text_instances": [{"text": "..."}, ...]}}}
         or {"img_id": {"text_instances": [...]}}
      2. VN-TAIR-Mini format:
         {"vn_001": {"texts": ["PHỞ BÒ HÀ NỘI", ...]}}
         or {"vn_001": ["PHỞ BÒ HÀ NỘI", ...]}
    """
    if not ann_json or not Path(ann_json).exists():
        return {}
    with open(ann_json, "r", encoding="utf-8") as f:
        raw = json.load(f)

    parsed: Dict[str, List[str]] = {}
    for key, val in raw.items():
        stem = Path(key).stem
        texts: List[str] = []
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    texts.append(str(item["text"]))
        elif isinstance(val, dict):
            if "texts" in val and isinstance(val["texts"], list):
                texts = [str(t) for t in val["texts"]]
            elif "text_instances" in val:
                texts = [str(x["text"]) for x in val["text_instances"] if "text" in x]
            elif "0" in val and isinstance(val["0"], dict) and "text_instances" in val["0"]:
                texts = [str(x["text"]) for x in val["0"]["text_instances"] if "text" in x]
        parsed[stem] = [t.strip() for t in texts if t and t.strip()]
    return parsed


def compute_psnr_numpy(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((255.0**2) / mse))


def compute_ssim_numpy(img1: np.ndarray, img2: np.ndarray) -> float:
    """Lightweight global luminance SSIM fallback when pyiqa/skimage is unavailable."""
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals = []
    for ch in range(3):
        xc, yc = x[..., ch], y[..., ch]
        mx, my = xc.mean(), yc.mean()
        vx, vy = xc.var(), yc.var()
        cov = np.mean((xc - mx) * (yc - my))
        ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / (
            (mx**2 + my**2 + c1) * (vx + vy + c2)
        )
        vals.append(ssim)
    return float(np.mean(vals))


class IQAEvaluator:
    def __init__(self, metric_names: Sequence[str], use_pyiqa: bool = True) -> None:
        self.metric_names = [m.lower() for m in metric_names]
        self.pyiqa_metrics: Dict[str, Any] = {}
        self.device = "cpu"
        if use_pyiqa:
            try:
                import pyiqa
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                name_map = {"ssim": "ssimc"}
                for m in self.metric_names:
                    try:
                        self.pyiqa_metrics[m] = pyiqa.create_metric(
                            name_map.get(m, m), device=self.device
                        )
                    except Exception as exc:
                        print(f"[IQA] Skipping pyiqa metric '{m}': {exc}")
            except ImportError:
                print("[IQA] pyiqa not installed; using built-in PSNR & SSIM fallback.")

    def score_pair(self, rest_pil: Image.Image, gt_pil: Optional[Image.Image]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        rest_np = np.array(rest_pil.convert("RGB"))
        gt_np = (
            np.array(gt_pil.convert("RGB").resize(rest_pil.size, Image.BICUBIC))
            if gt_pil is not None
            else None
        )

        if self.pyiqa_metrics:
            import torch
            import torchvision.transforms.functional as TF

            t_rest = TF.to_tensor(rest_pil.convert("RGB")).unsqueeze(0).to(self.device)
            t_gt = (
                TF.to_tensor(gt_pil.convert("RGB").resize(rest_pil.size, Image.BICUBIC))
                .unsqueeze(0)
                .to(self.device)
                if gt_pil is not None
                else None
            )
            with torch.no_grad():
                for name, fn in self.pyiqa_metrics.items():
                    is_nr = name in {"niqe", "musiq", "maniqa", "clipiqa"}
                    if is_nr:
                        out[name] = float(fn(t_rest).mean().item())
                    elif t_gt is not None:
                        out[name] = float(fn(t_rest, t_gt).mean().item())
        else:
            if gt_np is not None:
                if "psnr" in self.metric_names:
                    out["psnr"] = compute_psnr_numpy(rest_np, gt_np)
                if "ssim" in self.metric_names:
                    out["ssim"] = compute_ssim_numpy(rest_np, gt_np)
        return out


class OCREvaluator:
    def __init__(self, backend: str = "none", language: str = "en") -> None:
        self.backend = backend.lower()
        self.language = language
        self.engine = None
        if self.backend == "easyocr":
            import easyocr
            import torch

            langs = ["vi", "en"] if language == "vi" else ["en"]
            self.engine = easyocr.Reader(langs, gpu=torch.cuda.is_available())
        elif self.backend == "paddleocr":
            from paddleocr import PaddleOCR

            self.engine = PaddleOCR(use_angle_cls=True, lang=language, show_log=False)

    def read_texts(self, img_pil: Image.Image) -> List[str]:
        if self.backend == "none":
            return []
        arr = np.array(img_pil.convert("RGB"))
        if self.backend == "easyocr":
            res = self.engine.readtext(arr)
            return [text.strip() for (_, text, conf) in res if conf >= 0.25 and text.strip()]
        if self.backend == "paddleocr":
            res = self.engine.ocr(arr, cls=True)
            texts: List[str] = []
            if res and res[0]:
                for line in res[0]:
                    text, conf = line[1]
                    if conf >= 0.30 and text.strip():
                        texts.append(text.strip())
            return texts
        raise ValueError(f"Unsupported OCR backend: {self.backend}")


def evaluate_method_dir(
    method_name: str,
    pred_dir: Path,
    hq_dir: Optional[Path],
    annotations: Dict[str, List[str]],
    iqa_eval: IQAEvaluator,
    ocr_eval: OCREvaluator,
    language: str = "en",
    pred_texts_json: Optional[Path] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    img_dir = pred_dir / "images" if (pred_dir / "images").exists() else pred_dir
    pred_files = [
        f for f in sorted(img_dir.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    ]
    if not pred_files:
        raise RuntimeError(f"No images found in {img_dir}")

    # Optional precomputed OCR predictions JSON: {"img_id": ["word1", "word2"]}
    precomputed_ocr: Dict[str, List[str]] = {}
    if pred_texts_json and pred_texts_json.exists():
        with open(pred_texts_json, "r", encoding="utf-8") as f:
            precomputed_ocr = json.load(f)

    # Index HQ images by stem
    hq_map: Dict[str, Path] = {}
    if hq_dir and hq_dir.exists():
        for f in hq_dir.iterdir():
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                hq_map[f.stem] = f

    # Load efficiency stats if run_stats.json exists
    run_stats: Dict[str, Any] = {}
    stats_file = pred_dir / "run_stats.json"
    if stats_file.exists():
        with open(stats_file, "r", encoding="utf-8") as f:
            run_stats = json.load(f)

    rows: List[Dict[str, Any]] = []
    for pf in pred_files:
        stem = pf.stem
        rest_pil = Image.open(pf).convert("RGB")
        gt_pil = Image.open(hq_map[stem]).convert("RGB") if stem in hq_map else None

        row: Dict[str, Any] = {"method": method_name, "id": stem}
        row.update(iqa_eval.score_pair(rest_pil, gt_pil))

        if stem in annotations:
            if stem in precomputed_ocr:
                pred_texts = precomputed_ocr[stem]
            elif ocr_eval.backend != "none":
                pred_texts = ocr_eval.read_texts(rest_pil)
            else:
                pred_texts = []

            if ocr_eval.backend != "none" or stem in precomputed_ocr:
                text_scores = evaluate_text_pair(annotations[stem], pred_texts, language=language)
                row.update(text_scores)
                row["gt_texts"] = " | ".join(annotations[stem])
                row["pred_texts"] = " | ".join(pred_texts)

        rows.append(row)

    # Aggregate numeric columns
    summary: Dict[str, Any] = {"method": method_name, "num_images": len(rows)}
    numeric_keys = [
        "word_f1",
        "word_precision",
        "word_recall",
        "ned",
        "cer",
        "diacritic_retention",
        "psnr",
        "ssim",
        "lpips",
        "dists",
        "niqe",
        "musiq",
        "maniqa",
        "clipiqa",
    ]
    for k in numeric_keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            summary[k] = round(float(np.mean(vals)), 4)

    if run_stats:
        summary["sec_per_img"] = run_stats.get("mean_elapsed_sec")
        summary["peak_vram_mb"] = run_stats.get("max_peak_vram_mb")
        summary["ts_calls"] = run_stats.get("mean_ts_calls")
        summary["clip_calls"] = run_stats.get("mean_clip_calls")

    return summary, rows


def format_markdown_table(summaries: List[Dict[str, Any]]) -> str:
    cols = [
        ("method", "Method"),
        ("word_f1", "Word F1↑"),
        ("ned", "NED↑"),
        ("cer", "CER↓"),
        ("diacritic_retention", "Diac.↑"),
        ("psnr", "PSNR↑"),
        ("ssim", "SSIM↑"),
        ("lpips", "LPIPS↓"),
        ("niqe", "NIQE↓"),
        ("sec_per_img", "Sec/Img↓"),
        ("ts_calls", "TS Calls"),
        ("clip_calls", "CLIP Calls"),
    ]
    present = [(k, lbl) for k, lbl in cols if any(s.get(k) is not None for s in summaries)]
    header = "| " + " | ".join(lbl for _, lbl in present) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(present))) + "|"
    lines = [header, sep]
    for s in summaries:
        vals = []
        for k, _ in present:
            v = s.get(k)
            if v is None:
                vals.append("—")
            elif isinstance(v, float):
                vals.append(f"{v*100:.2f}%" if k in {"word_f1", "ned", "cer", "diacritic_retention"} else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def format_latex_table(summaries: List[Dict[str, Any]], caption: str = "Quantitative evaluation.") -> str:
    cols = [
        ("method", "Method"),
        ("word_f1", "F1 ($\\uparrow$)"),
        ("ned", "NED ($\\uparrow$)"),
        ("cer", "CER ($\\downarrow$)"),
        ("psnr", "PSNR ($\\uparrow$)"),
        ("ssim", "SSIM ($\\uparrow$)"),
        ("lpips", "LPIPS ($\\downarrow$)"),
        ("sec_per_img", "Time (s)"),
    ]
    present = [(k, lbl) for k, lbl in cols if any(s.get(k) is not None for s in summaries)]
    col_spec = "l" + "r" * (len(present) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(lbl for _, lbl in present) + " \\\\",
        "\\midrule",
    ]
    for s in summaries:
        cells = []
        for k, _ in present:
            v = s.get(k)
            if v is None:
                cells.append("--")
            elif k == "method":
                cells.append(str(v).replace("_", "\\_"))
            elif isinstance(v, float):
                cells.append(f"{v*100:.2f}" if k in {"word_f1", "ned", "cer"} else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append(" & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        "\\label{tab:main_results}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TAIR restoration outputs.")
    parser.add_argument("--outputs_root", type=str, required=True, help="Folder containing one subfolder per method")
    parser.add_argument("--hq_dir", type=str, default=None, help="Ground-truth HQ images folder")
    parser.add_argument("--ann_json", type=str, default=None, help="Annotations JSON (Real-Text/SA-Text/VN-TAIR-Mini)")
    parser.add_argument("--methods", nargs="+", default=None, help="Subset of method subfolders to evaluate")
    parser.add_argument("--ocr_backend", type=str, default="none", choices=["none", "easyocr", "paddleocr"])
    parser.add_argument("--language", type=str, default="en", choices=["en", "vi"])
    parser.add_argument("--no_pyiqa", action="store_true", help="Disable pyiqa and use numpy PSNR/SSIM")
    parser.add_argument("--save_dir", type=str, default=None)
    args = parser.parse_args()

    outputs_root = Path(args.outputs_root)
    if args.methods:
        method_dirs = [outputs_root / m for m in args.methods]
    else:
        method_dirs = [d for d in sorted(outputs_root.iterdir()) if d.is_dir()]

    annotations = load_annotations(args.ann_json)
    iqa_eval = IQAEvaluator(
        ["psnr", "ssim", "lpips", "dists", "niqe", "musiq", "maniqa", "clipiqa"],
        use_pyiqa=not args.no_pyiqa,
    )
    ocr_eval = OCREvaluator(backend=args.ocr_backend, language=args.language)

    summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    for mdir in method_dirs:
        if not mdir.exists():
            print(f"[Warn] Skipping missing method dir: {mdir}")
            continue
        summary, rows = evaluate_method_dir(
            method_name=mdir.name,
            pred_dir=mdir,
            hq_dir=Path(args.hq_dir) if args.hq_dir else None,
            annotations=annotations,
            iqa_eval=iqa_eval,
            ocr_eval=ocr_eval,
            language=args.language,
        )
        summaries.append(summary)
        all_rows.extend(rows)

    save_dir = Path(args.save_dir or outputs_root / "_evaluation")
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    if all_rows:
        fieldnames = sorted({k for r in all_rows for k in r.keys()})
        with open(save_dir / "per_image_metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    md_table = format_markdown_table(summaries)
    tex_table = format_latex_table(summaries)

    (save_dir / "summary_table.md").write_text(md_table, encoding="utf-8")
    (save_dir / "summary_table.tex").write_text(tex_table, encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(md_table)
    print(f"\nSaved artifacts to: {save_dir}")


if __name__ == "__main__":
    main()
