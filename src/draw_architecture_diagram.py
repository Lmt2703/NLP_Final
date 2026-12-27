"""
Generate a publication-ready architecture diagram for CAAS-TeReDiff (ACL Short Paper Figure 1).
Outputs both vector PDF and 300-DPI PNG into report/figures/.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#F4F6FA", ec="#2B4C7E", lw=1.6, title_size=9.5, sub_size=7.6, bold=True, linestyle="-"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold" if bold else "normal",
            color="#1B2430",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#3D4B5C",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold" if bold else "normal",
            color="#1B2430",
            zorder=4,
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.5, rad=0.0, label="", lx=None, ly=None, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=7.4, color=color, fontweight="bold", zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Background container for Proposed CAAS Module (Training-Free)
    caas_bg = FancyBboxPatch(
        (2.45, 0.14),
        7.80,
        1.64,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#FFF8EE",
        edgecolor="#D97706",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(caas_bg)
    ax.text(
        6.35,
        0.26,
        "Proposed Training-Free CAAS Module (Replaces All-50-Step Unfiltered Prompting)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#B45309",
        zorder=2,
    )

    # Top Row: Core TeReDiff Backbone
    draw_box(ax, 0.20, 2.72, 1.25, 0.95, "Degraded\nImage $I_{LQ}$", "512x512 RGB", fc="#EEF2F6", ec="#475569")
    draw_box(ax, 1.85, 2.72, 1.55, 0.95, "SwinIR + VAE", "Frozen Cleaner\n& Encoder", fc="#E8F1FD", ec="#2563EB")
    draw_box(ax, 3.85, 2.62, 2.70, 1.15, "ControlLDM (SD 2.1 + ControlNet)", "Iterative Denoising ($T=50$ steps)\nU-Net Decoder Features $F_t$", fc="#DBEAFE", ec="#1D4ED8", lw=1.9)
    draw_box(ax, 7.05, 2.72, 1.35, 0.95, "VAE Decoder", "Latent $z_0 \\to$ RGB", fc="#E8F1FD", ec="#2563EB")
    draw_box(ax, 8.80, 2.72, 1.45, 0.95, "Restored\nImage $\\hat{I}_{HQ}$", "Sharp Scene\n+ Faithful Text", fc="#DCFCE7", ec="#15803D", lw=1.8)

    # Arrows across top row
    draw_arrow(ax, 1.47, 3.19, 1.83, 3.19)
    draw_arrow(ax, 3.42, 3.19, 3.83, 3.19, label="$c$", ly=3.36)
    draw_arrow(ax, 6.57, 3.19, 7.03, 3.19, label="$z_0$", ly=3.36)
    draw_arrow(ax, 8.42, 3.19, 8.78, 3.19)

    # Bottom Row: Proposed CAAS Components
    draw_box(
        ax, 2.65, 0.48, 1.75, 1.15,
        "1. Warmup & Step Gate",
        "Skip $i < W$ (noisy)\nSpot every $K$ steps",
        fc="#FEF3C7", ec="#D97706"
    )
    draw_box(
        ax, 4.70, 0.48, 1.70, 1.15,
        "2. TESTR Spotter",
        "Outputs polygons,\n$s_{det}$ & char $p_{char}$",
        fc="#E0E7FF", ec="#4338CA"
    )
    draw_box(
        ax, 6.70, 0.48, 1.75, 1.15,
        "3. Joint Conf. Gate",
        "$s_{joint}=s_{det}\\cdot s_{char}$\n+ Optional 2-step check",
        fc="#FEF3C7", ec="#D97706"
    )
    draw_box(
        ax, 8.72, 0.48, 1.38, 1.15,
        "4. CLIP Cache",
        "Empty fix + skip\nif prompt same",
        fc="#FCE7F3", ec="#BE185D"
    )

    # External Multilingual OCR branch (left bottom)
    draw_box(
        ax, 0.20, 0.48, 1.95, 1.15,
        "Ext. Multilingual OCR",
        "(VN-TAIR-Mini Track)\nVietnamese Diacritics",
        fc="#F0FDF4", ec="#15803D", linestyle="--"
    )

    # Connections between top and bottom
    draw_arrow(ax, 5.00, 2.60, 3.52, 1.66, color="#B45309", label="U-Net $F_t$", lx=4.72, ly=2.22)
    draw_arrow(ax, 4.42, 1.05, 4.68, 1.05, color="#B45309")
    draw_arrow(ax, 6.42, 1.05, 6.68, 1.05, color="#B45309")
    draw_arrow(ax, 8.47, 1.05, 8.70, 1.05, color="#B45309")

    # Feedback arrow from CLIP Cache back to ControlLDM cross-attention
    draw_arrow(
        ax, 9.41, 1.66, 6.20, 2.60,
        color="#BE185D", rad=0.14, label="Cached $c_{txt}$ (step $t-1$)", lx=8.25, ly=2.45
    )

    # Optional external OCR arrow (SwinIR -> Ext OCR -> ControlLDM)
    draw_arrow(ax, 2.20, 2.70, 1.18, 1.66, color="#15803D", ls="--", label="Cleaned", lx=1.35, ly=2.24)
    draw_arrow(ax, 1.80, 1.66, 4.10, 2.60, color="#15803D", ls="--", rad=-0.12)

    out_dir = Path("report/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.15)
    fig.savefig(out_dir / "caas_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "caas_architecture.pdf", bbox_inches="tight")
    print("Saved architecture diagrams to report/figures/caas_architecture.{png,pdf}")


if __name__ == "__main__":
    main()
