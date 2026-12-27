# Text-Aware Image Restoration with Diffusion Models (TAIR / TeReDiff)

**NLP Final Project — HCMUS (VNU-HCM)**

Empirical benchmark, inference-time optimization (**CAAS-TeReDiff**), and Vietnamese diacritic stress-testing (**VN-TAIR-Mini**) built upon the official [cvlab-kaist/TAIR](https://github.com/cvlab-kaist/TAIR) (*Text-Aware Image Restoration with Diffusion Models*, Min et al., ICLR 2026).

## Key Highlights

- **Track A (Controlled Benchmark):** Fair evaluation of `Raw LQ`, `SwinIR`, `DiffBIR v2.1`, `TeReDiff (Null Prompt)`, and `TeReDiff (Official Dynamic Prompt)` under shared deterministic initial noise $x_T$.
- **Track B (`CAAS-TeReDiff` — Training-Free Proposed Enhancement):**
  - **Warmup Skipping & Adaptive-Step Spotting ($K$):** Skips noisy early timesteps ($t > t_{\text{start}}$) and runs `TESTR` every $K$ steps instead of all 50 steps.
  - **Joint Detection–Character Confidence Gating:** Combines detection confidence $s_{\text{det}}$ with geometric-mean character softmax confidence $s_{\text{char}}$ from `TESTR`'s `rec_scores`, plus optional 2-step temporal consensus.
  - **Empty-Prompt Fix & OpenCLIP Embedding Cache:** Eliminates redundant 24-layer OpenCLIP re-encoding when text is empty or unchanged.
  - **External Multilingual OCR Guidance:** Bridges `TESTR`'s 96-character ASCII vocabulary limitation on diacritic-rich Vietnamese scenes.
- **Vietnamese Pilot Benchmark (`VN-TAIR-Mini`):** 3-level blind degradation suite with a dedicated **Diacritic Retention Rate** metric alongside Word F1, NED, CER, and 8 IQA metrics.

## Repository Structure

```text
├── configs/benchmark_config.yaml       # Track A/B methods & ablation grid
├── src/
│   ├── caas_sampler.py                 # CAAS-TeReDiff & External-OCR sampler
│   ├── run_benchmark.py                # Unified runner with latency/VRAM logging
│   ├── evaluate.py                     # Text (F1/NED/CER/Diacritic) + IQA + LaTeX tables
│   ├── build_vn_tair_mini.py           # 3-level blind degradation dataset builder
│   └── visualize_results.py            # Side-by-side zoom-in paper figure generator
├── notebooks/TAIR_Experiments_Colab.ipynb  # End-to-end Google Colab / Kaggle GPU notebook
├── data/vn_tair_mini/                  # Pilot Vietnamese scene text samples & annotations
└── report/                             # ACL Short Paper (<= 4 pages, English) LaTeX source
```

## Quick Start on Google Colab (GPU)

1. Open `notebooks/TAIR_Experiments_Colab.ipynb` in Google Colab (select a T4 / L4 / A100 GPU runtime).
2. Run Cells 1–9 sequentially: code is pulled directly from this repository, while heavy pretrained weights and experiment outputs are persisted in Google Drive (`MyDrive/NLP_Final_TAIR/`).
3. See `PROJECT_GUIDE.md` for full local & Overleaf report compilation instructions.
