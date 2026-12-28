#!/usr/bin/env python3
"""
Analyze real Kaggle GPU benchmark results (Real-Text, Ablation, VN-TAIR-Mini)
and generate publication-grade figures for the ACL Short Paper.

Outputs:
  - Console + outputs/error_analysis_report.json (real per-image statistics & case studies)
  - report/figures/results_charts.pdf & .png (Accuracy-Latency Pareto + VN-TAIR-Mini chart)
  - report/figures/qualitative_real_text_zoom.pdf & .png (Text-focused zoomed comparison)
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analyze_real_text():
    rows = load_csv(OUT_DIR / "real_text" / "_evaluation" / "per_image_metrics.csv")
    by_img = defaultdict(dict)
    for r in rows:
        by_img[r["id"]][r["method"]] = r

    # 1. Compare caas_terediff_stable vs terediff_official
    wins, losses, ties = [], [], []
    diffbir_hallucinations = []
    zero_recall_all = []
    multi_word_collapse = []

    for img_id, m in sorted(by_img.items()):
        f1_stable = float(m["caas_terediff_stable"]["word_f1"])
        f1_off = float(m["terediff_official"]["word_f1"])
        f1_null = float(m["terediff_null"]["word_f1"])
        f1_diffbir = float(m["diffbir_v21"]["word_f1"])
        f1_lq = float(m["raw_lq"]["word_f1"])
        ned_stable = float(m["caas_terediff_stable"]["ned"])
        ned_off = float(m["terediff_official"]["ned"])

        entry = {
            "id": img_id,
            "gt": m["terediff_official"]["gt_texts"],
            "lq_pred": m["raw_lq"]["pred_texts"],
            "swinir_pred": m["swinir"]["pred_texts"],
            "diffbir_pred": m["diffbir_v21"]["pred_texts"],
            "null_pred": m["terediff_null"]["pred_texts"],
            "off_pred": m["terediff_official"]["pred_texts"],
            "k5_pred": m["caas_terediff_k5"]["pred_texts"],
            "stable_pred": m["caas_terediff_stable"]["pred_texts"],
            "f1_lq": round(f1_lq, 4),
            "f1_diffbir": round(f1_diffbir, 4),
            "f1_null": round(f1_null, 4),
            "f1_off": round(f1_off, 4),
            "f1_stable": round(f1_stable, 4),
            "ned_off": round(ned_off, 4),
            "ned_stable": round(ned_stable, 4),
            "delta_f1": round(f1_stable - f1_off, 4),
        }

        if f1_stable > f1_off + 1e-6:
            wins.append(entry)
        elif f1_off > f1_stable + 1e-6:
            losses.append(entry)
        else:
            ties.append(entry)

        if f1_stable > f1_diffbir + 1e-6 or (f1_off > f1_diffbir + 1e-6):
            diffbir_hallucinations.append(entry)

        if max(f1_lq, f1_diffbir, f1_null, f1_off, f1_stable) == 0.0:
            zero_recall_all.append(entry)

        gt_words = [w.strip() for w in entry["gt"].split("|") if w.strip()]
        if len(gt_words) >= 4 and f1_stable < 0.25:
            multi_word_collapse.append(entry)

    wins.sort(key=lambda x: -x["delta_f1"])
    losses.sort(key=lambda x: x["delta_f1"])

    print("=" * 72)
    print(f"REAL-TEXT PER-IMAGE ANALYSIS ({len(by_img)} images)")
    print(f"  CAAS+Stable vs Official: {len(wins)} wins | {len(losses)} losses | {len(ties)} ties")
    print(f"  Zero F1 across ALL methods (tiny/extreme blur E2): {len(zero_recall_all)} / {len(by_img)} ({100*len(zero_recall_all)/len(by_img):.1f}%)")
    print(f"  Cases where TeReDiff/CAAS beats DiffBIR (E1 hallucination): {len(diffbir_hallucinations)}")
    print("\nTop CAAS+Stable WINS over TeReDiff Official:")
    for e in wins[:8]:
        print(f"  {e['id']}: GT=[{e['gt']}]")
        print(f"    LQ=[{e['lq_pred']}] | DiffBIR=[{e['diffbir_pred']}] | Off=[{e['off_pred']}] (F1={e['f1_off']}) -> Stable=[{e['stable_pred']}] (F1={e['f1_stable']})")
    print("\nTop CAAS+Stable LOSSES vs TeReDiff Official:")
    for e in losses[:5]:
        print(f"  {e['id']}: GT=[{e['gt']}]")
        print(f"    Off=[{e['off_pred']}] (F1={e['f1_off']}) vs Stable=[{e['stable_pred']}] (F1={e['f1_stable']})")
    print("\nDiffBIR E1 Hallucination Examples (where CAAS+Stable succeeds):")
    for e in diffbir_hallucinations[:8]:
        print(f"  {e['id']}: GT=[{e['gt']}] | DiffBIR=[{e['diffbir_pred']}] (F1={e['f1_diffbir']}) | Stable=[{e['stable_pred']}] (F1={e['f1_stable']})")

    return {
        "n_images": len(by_img),
        "stable_vs_official": {"wins": len(wins), "losses": len(losses), "ties": len(ties)},
        "zero_f1_all_methods": len(zero_recall_all),
        "top_wins": wins[:8],
        "top_losses": losses[:5],
        "diffbir_hallucinations": diffbir_hallucinations[:10],
        "dense_text_collapse": multi_word_collapse[:8],
    }


def analyze_vn_tair():
    rows = load_csv(OUT_DIR / "vn_tair_mini_lv2" / "_evaluation" / "per_image_metrics.csv")
    by_img = defaultdict(dict)
    for r in rows:
        by_img[r["id"]][r["method"]] = r

    # Summarize diacritic retention & concrete examples
    zero_f1_counts = defaultdict(int)
    examples = []
    for img_id, m in sorted(by_img.items()):
        for meth, r in m.items():
            if float(r["word_f1"]) == 0.0:
                zero_f1_counts[meth] += 1
        # Collect rich examples where predictions exist so we can see exact diacritic corruption
        ned_off = float(m["terediff_official"]["ned"])
        ned_ext = float(m["ext_ocr_terediff"]["ned"])
        ned_swin = float(m["swinir"]["ned"])
        if max(ned_off, ned_ext, ned_swin) >= 0.35:
            examples.append({
                "id": img_id,
                "gt": m["terediff_official"]["gt_texts"],
                "swinir_pred": m["swinir"]["pred_texts"],
                "swinir_diac": round(float(m["swinir"]["diacritic_retention"]), 3),
                "off_pred": m["terediff_official"]["pred_texts"],
                "off_diac": round(float(m["terediff_official"]["diacritic_retention"]), 3),
                "k5_pred": m["caas_terediff_k5"]["pred_texts"],
                "ext_pred": m["ext_ocr_terediff"]["pred_texts"],
                "ext_diac": round(float(m["ext_ocr_terediff"]["diacritic_retention"]), 3),
                "ned_off": round(ned_off, 3),
                "ned_ext": round(ned_ext, 3),
            })

    examples.sort(key=lambda x: -max(x["ned_off"], x["ned_ext"]))
    print("\n" + "=" * 72)
    print(f"VN-TAIR-MINI (Lv2) PER-IMAGE ANALYSIS ({len(by_img)} images)")
    print("  Images with F1 == 0.0 per method:", dict(zero_f1_counts))
    print("\nTop Vietnamese examples showing diacritic corruption (E5):")
    for e in examples[:10]:
        print(f"  {e['id']} (NED off={e['ned_off']}, ext={e['ned_ext']} | Diac swin={e['swinir_diac']}, off={e['off_diac']}, ext={e['ext_diac']}):")
        print(f"    GT     : {e['gt']}")
        print(f"    SwinIR : {e['swinir_pred']}")
        print(f"    Off    : {e['off_pred']}")
        print(f"    ExtOCR : {e['ext_pred']}")

    return {
        "n_images": len(by_img),
        "zero_f1_per_method": dict(zero_f1_counts),
        "examples": examples[:12],
    }


def plot_results_charts():
    rt_summary = {r["method"]: r for r in load_json(OUT_DIR / "real_text" / "_evaluation" / "metrics_summary.json")}
    ab_summary = {r["method"]: r for r in load_json(OUT_DIR / "real_text_ablation" / "_evaluation" / "metrics_summary.json")}
    vn_summary = {r["method"]: r for r in load_json(OUT_DIR / "vn_tair_mini_lv2" / "_evaluation" / "metrics_summary.json")}

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, top=0.88, bottom=0.17)

    # ------------------------------------------------------------------
    # Panel (a): Accuracy (Word F1 %) vs Latency (s/img) on Real-Text
    # ------------------------------------------------------------------
    points = [
        ("DiffBIR v2.1", rt_summary["diffbir_v21"], "#7f8c8d", "s", (6, -12)),
        ("TeReDiff (Null)", rt_summary["terediff_null"], "#5d6d7e", "D", (-4, 8)),
        ("TeReDiff (Off.)", rt_summary["terediff_official"], "#c0392b", "^", (-62, -14)),
        ("CAAS K=1", ab_summary["caas_k1"], "#e67e22", "o", (-24, -15)),
        ("CAAS K=10", ab_summary["caas_k10"], "#2980b9", "o", (6, -11)),
        ("CAAS K=5", ab_summary["caas_k5"], "#2980b9", "o", (7, 4)),
        ("CAAS K=3", ab_summary["caas_k3"], "#16a085", "o", (7, -3)),
        ("CAAS+Stable\n(Ours)", rt_summary["caas_terediff_stable"], "#1e8449", "*", (-54, 10)),
    ]

    # Connect CAAS K-ablation curve (K=10 -> K=5 -> K=3 -> K=1)
    k_order = ["caas_k10", "caas_k5", "caas_k3", "caas_k1"]
    kx = [ab_summary[k]["sec_per_img"] for k in k_order]
    ky = [ab_summary[k]["word_f1"] * 100 for k in k_order]
    ax1.plot(kx, ky, "--", color="#2980b9", alpha=0.55, linewidth=1.3, zorder=1, label="CAAS interval sweep ($K$)")

    # Reference horizontal line for TeReDiff Official F1
    off_f1 = rt_summary["terediff_official"]["word_f1"] * 100
    off_t = rt_summary["terediff_official"]["sec_per_img"]
    ax1.axhline(off_f1, color="#c0392b", linestyle=":", linewidth=1.0, alpha=0.6, zorder=0)

    for label, rec, color, marker, offset in points:
        x = rec["sec_per_img"]
        y = rec["word_f1"] * 100
        ms = 145 if marker == "*" else 52
        edge = "#0b3d1e" if marker == "*" else "white"
        ax1.scatter(x, y, s=ms, c=color, marker=marker, edgecolors=edge, linewidths=0.8, zorder=3)
        weight = "bold" if "Ours" in label or "Off." in label else "normal"
        ax1.annotate(
            label,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight=weight,
            color="#111111" if weight == "bold" else "#2c3e50",
        )

    # Highlight speedup + F1 gain arrow from Official -> CAAS+Stable
    st_t = rt_summary["caas_terediff_stable"]["sec_per_img"]
    st_f1 = rt_summary["caas_terediff_stable"]["word_f1"] * 100
    ax1.annotate(
        "",
        xy=(st_t + 0.45, st_f1 + 0.05),
        xytext=(off_t - 0.35, off_f1 + 0.25),
        arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.5, ls="-", connectionstyle="arc3,rad=0.18"),
        zorder=2,
    )
    ax1.text(
        35.3, 32.35,
        "$-22.1\\%$ time\n$+2.80$ pp F1",
        fontsize=7.9, fontweight="bold", color="#1e8449", ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#eafaf1", edgecolor="#1e8449", lw=0.75),
    )

    ax1.set_title("(a) Accuracy vs. Latency on Real-Text (50 imgs)", fontweight="bold", pad=8)
    ax1.set_xlabel("Mean Inference Latency (sec / image) $\\leftarrow$ faster")
    ax1.set_ylabel("OCR Word F1 (%) $\\uparrow$")
    ax1.set_xlim(26.8, 40.3)
    ax1.set_ylim(24.0, 35.2)
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (b): VN-TAIR-Mini (Lv2) Cross-Lingual & Diacritic Retention
    # ------------------------------------------------------------------
    vn_methods = [
        ("Raw LQ", "raw_lq"),
        ("SwinIR", "swinir"),
        ("DiffBIR", "diffbir_v21"),
        ("TeReDiff\n(Off.)", "terediff_official"),
        ("CAAS\n(K=5)", "caas_terediff_k5"),
        ("Ext-OCR\nTeReDiff", "ext_ocr_terediff"),
    ]
    x_pos = np.arange(len(vn_methods))
    w = 0.25

    f1_vals = [vn_summary[k]["word_f1"] * 100 for _, k in vn_methods]
    ned_vals = [vn_summary[k]["ned"] * 100 for _, k in vn_methods]
    diac_vals = [vn_summary[k]["diacritic_retention"] * 100 for _, k in vn_methods]

    b1 = ax2.bar(x_pos - w, f1_vals, width=w, label="Word F1 (%)", color="#2c3e50", edgecolor="white", linewidth=0.5)
    b2 = ax2.bar(x_pos, ned_vals, width=w, label="NED (%)", color="#2980b9", edgecolor="white", linewidth=0.5)
    b3 = ax2.bar(x_pos + w, diac_vals, width=w, label="Diacritic Ret. (%)", color="#e67e22", edgecolor="white", linewidth=0.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.6,
                f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.8, color="#222222",
            )

    # Annotate Real-Text English F1 ceiling (~32.6%) for contrast
    ax2.axhline(32.6, color="#1e8449", linestyle="--", linewidth=1.0, alpha=0.75)
    ax2.text(5.45, 33.4, "English Real-Text F1 (32.6%)", fontsize=7.5, color="#1e8449", ha="right", style="italic")

    ax2.set_title("(b) Vietnamese Stress Test: VN-TAIR-Mini (Lv2)", fontweight="bold", pad=8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for lbl, _ in vn_methods], fontsize=8.0)
    ax2.set_ylabel("Score (%) $\\uparrow$")
    ax2.set_ylim(0, 44.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=3, borderpad=0.3, columnspacing=0.9, handletextpad=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    pdf_path = FIG_DIR / "results_charts.pdf"
    png_path = FIG_DIR / "results_charts.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved publication chart: {pdf_path} & {png_path}")


def build_text_focused_qualitative_figure():
    """
    Re-crop the 6 clean top-row panels from report/figures/qualitative_real_text.png
    so the magnified strip highlights the actual text region ("NO SMOKING ON CAMPUS"
    + CJK line) rather than the cigarette icon.
    """
    src_path = FIG_DIR / "qualitative_real_text.png"
    img = Image.open(src_path).convert("RGB")
    arr = np.array(img)
    H, W, _ = arr.shape
    print(f"\nLoaded qualitative_real_text.png: {W}x{H}")

    # Detect non-white rows/columns to locate the 6 top-row panels automatically
    is_nonwhite = np.any(arr < 248, axis=2)

    # Top-row image band sits below the title text (y > 40) and above the gap before bottom zoom row
    row_cov = is_nonwhite.mean(axis=1)
    # Find contiguous y-segments with >70% non-white coverage
    segs_y = []
    in_seg = False
    start = 0
    for y in range(H):
        if row_cov[y] > 0.70 and not in_seg:
            in_seg = True
            start = y
        elif row_cov[y] <= 0.70 and in_seg:
            in_seg = False
            if y - start > 50:
                segs_y.append((start, y))
    if in_seg and H - start > 50:
        segs_y.append((start, H))

    top_y0, top_y1 = segs_y[0]
    top_band = arr[top_y0:top_y1, :, :]
    col_cov = np.any(top_band < 248, axis=2).mean(axis=0)

    segs_x = []
    in_seg = False
    for x in range(W):
        if col_cov[x] > 0.70 and not in_seg:
            in_seg = True
            start = x
        elif col_cov[x] <= 0.70 and in_seg:
            in_seg = False
            if x - start > 100:
                segs_x.append((start, x))
    if in_seg and W - start > 100:
        segs_x.append((start, W))

    print(f"Detected top row y=[{top_y0}, {top_y1}], {len(segs_x)} panels x={segs_x}")
    assert len(segs_x) == 6, f"Expected 6 panels, found {len(segs_x)}"

    titles = [
        "LQ Input",
        "SwinIR",
        "DiffBIR v2.1",
        "TeReDiff (Off.)",
        "CAAS-TeReDiff (Ours)",
        "HQ (GT)",
    ]

    # Each panel is ~square (top_y1 - top_y0). The text region ("NO SMOKING ON CAMPUS" + CJK)
    # occupies roughly y_frac in [0.76, 0.99] and x_frac in [0.04, 0.96].
    crops = []
    full_panels = []
    for (x0, x1) in segs_x:
        panel = arr[top_y0:top_y1, x0:x1, :]
        ph, pw, _ = panel.shape
        cy0, cy1 = int(ph * 0.755), int(ph * 0.995)
        cx0, cx1 = int(pw * 0.03), int(pw * 0.97)
        crops.append(panel[cy0:cy1, cx0:cx1, :])
        full_panels.append(panel)

    # Create a sleek 2-row figure:
    # Row 1: Text-region zoom ("NO SMOKING ON CAMPUS" + CJK) across all 6 methods
    # Row 2: Ultra-zoom on the word "CAMPUS" (where DiffBIR hallucinates "CAMPOS"!)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
    })

    fig, axes = plt.subplots(2, 6, figsize=(11.4, 1.95), dpi=300,
                             gridspec_kw={"height_ratios": [1.05, 0.95], "hspace": 0.08, "wspace": 0.04})

    for i, (crop, title) in enumerate(zip(crops, titles)):
        ch, cw, _ = crop.shape
        # Row 0: Full text strip (English + CJK)
        ax_top = axes[0, i]
        ax_top.imshow(crop)
        color = "#c0392b" if i == 2 else ("#1e8449" if i == 4 else "#111111")
        weight = "bold" if i in (2, 4, 5) else "normal"
        ax_top.set_title(title, fontsize=9.0, fontweight=weight, color=color, pad=4)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for sp in ax_top.spines.values():
            sp.set_edgecolor("#c0392b" if i == 2 else ("#1e8449" if i == 4 else "#555555"))
            sp.set_linewidth(1.5 if i in (2, 4) else 0.7)

        # Draw highlight box on "CAMPUS" region inside Row 0
        bx0, bx1 = int(cw * 0.635), int(cw * 0.965)
        by0, by1 = int(ch * 0.05), int(ch * 0.44)
        rect = patches.Rectangle(
            (bx0, by0), bx1 - bx0, by1 - by0,
            linewidth=1.1, edgecolor="#e74c3c" if i == 2 else "#27ae60", facecolor="none", linestyle="--"
        )
        if i in (2, 3, 4, 5):
            ax_top.add_patch(rect)

        # Row 1: Tight zoom on "CAMPUS"
        ax_bot = axes[1, i]
        campus_crop = crop[by0:by1, bx0:bx1, :]
        ax_bot.imshow(campus_crop)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        for sp in ax_bot.spines.values():
            sp.set_edgecolor("#c0392b" if i == 2 else ("#1e8449" if i == 4 else "#888888"))
            sp.set_linewidth(1.5 if i in (2, 4) else 0.7)

        # Compact status caption under Row 1
        sub_labels = [
            "Blurry (LQ)",
            "Oversmoothed",
            "\"CAMPOS\" (E1!)",
            "\"CAMPUS\" (38.8s)",
            "\"CAMPUS\" (29.6s)",
            "Ground Truth",
        ]
        ax_bot.set_xlabel(
            sub_labels[i],
            fontsize=7.8,
            fontweight="bold" if i in (2, 4) else "normal",
            color="#c0392b" if i == 2 else ("#1e8449" if i == 4 else "#333333"),
            labelpad=3,
        )

    out_pdf = FIG_DIR / "qualitative_real_text_zoom.pdf"
    out_png = FIG_DIR / "qualitative_real_text_zoom.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved text-focused qualitative zoom: {out_pdf} & {out_png}")


def main():
    rt_report = analyze_real_text()
    vn_report = analyze_vn_tair()
    report_path = OUT_DIR / "error_analysis_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"real_text": rt_report, "vn_tair_mini_lv2": vn_report}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full error analysis report: {report_path}")

    plot_results_charts()
    build_text_focused_qualitative_figure()


if __name__ == "__main__":
    main()
