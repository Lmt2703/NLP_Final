# Text-Aware Image Restoration with Diffusion Models (TAIR / TeReDiff)

**NLP Final Project — Faculty of Information Technology, University of Science (VNU-HCM)**

Controlled empirical benchmark, training-free inference optimization (**CAAS-TeReDiff**), and Vietnamese diacritic stress-testing (**VN-TAIR-Mini**) built upon [cvlab-kaist/TAIR](https://github.com/cvlab-kaist/TAIR) (*Text-Aware Image Restoration with Diffusion Models*, Min et al., ICLR 2026).

## Main Experimental Results (Kaggle Tesla T4, 50 images, seed 25)

### 1. Real-Text Benchmark
| Method | Word F1 (↑) | NED (↑) | CER (↓) | PSNR (↑) | LPIPS (↓) | NIQE (↓) | Time (s/img) | TESTR / CLIP Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw LQ | 22.00% | 27.28% | 72.86% | 26.30 | 0.4104 | 9.99 | 0.004s | 0 / 0 |
| SwinIR | 20.67% | 27.52% | 72.71% | **26.31** | **0.2986** | 9.73 | 0.21s | 0 / 0 |
| DiffBIR v2.1 | 25.67% | 38.58% | 61.17% | 22.43 | 0.4940 | 8.67 | 27.97s | 0 / 0 |
| TeReDiff (Null) | 28.12% | 38.88% | 61.73% | 23.81 | 0.3341 | 6.83 | 28.00s | 0 / 0 |
| TeReDiff (Official) | 29.80% | 42.09% | **57.86%** | 23.69 | 0.3357 | 6.85 | 38.84s | 50 / 50.0 |
| CAAS-TeReDiff ($K=5$) | 27.99% | 41.91% | 59.01% | 23.71 | 0.3318 | 6.66 | **29.57s** (-23.9%) | 8 / 1.48 |
| **CAAS+Stable (Ours)** | **32.60%** (+2.80 pp) | **42.35%** | 58.17% | 23.66 | 0.3209 | **6.26** | **30.25s** (-22.1%) | **11 / 1.32** |

### 2. Vietnamese Stress Test (`VN-TAIR-Mini`, Lv2 — 50 real VinText scenes, 705 GT words, 80.0% diacritics)
| Method | Word F1 (↑) | NED (↑) | CER (↓) | Diacritic Ret. (↑) | PSNR (↑) | NIQE (↓) | Time (s/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw LQ | 4.47% | 9.91% | 91.14% | 18.76% | 21.40 | 8.04 | 0.001s |
| SwinIR | 8.91% | 16.44% | 85.17% | **32.48%** | **23.43** | 7.95 | 0.14s |
| DiffBIR v2.1 | 7.21% | 18.72% | 84.15% | 30.70% | 19.93 | 5.10 | 28.04s |
| TeReDiff (Official) | **9.02%** | **21.43%** | 82.99% | 28.10% | 20.86 | **5.02** | 38.84s |
| CAAS-TeReDiff ($K=5$) | 8.57% | 20.18% | 84.48% | 25.09% | 20.78 | 5.02 | 29.74s |
| Ext-OCR-TeReDiff | 8.86% | 21.29% | **82.35%** | 25.10% | 20.92 | 5.28 | **28.50s** (-26.6%) |

## Repository Structure

```text
├── configs/benchmark_config.yaml          # Track A/B methods & ablation grid
├── src/
│   ├── caas_sampler.py                    # CAAS-TeReDiff & External-OCR sampler
│   ├── run_benchmark.py                   # Unified runner with latency/VRAM logging
│   ├── evaluate.py                        # Text (F1/NED/CER/Diacritic) + 8-IQA + LaTeX tables
│   ├── download_vintext_and_build.py      # Curates 50 sharp VinText scenes -> VN-TAIR-Mini
│   ├── build_vn_tair_mini.py              # 3-level blind degradation dataset builder
│   ├── visualize_results.py               # Side-by-side comparison grid generator
│   ├── draw_architecture_diagram.py       # CAAS-TeReDiff architecture diagram generator
│   └── analyze_and_plot_results.py        # Error analysis (E1-E5) & paper charts
├── notebooks/
│   ├── TAIR_Experiments_Colab.ipynb       # Clean Colab / Kaggle experiment template
│   └── nlp-final.ipynb                    # Executed Kaggle Tesla T4 notebook (0 errors)
├── data/vn_tair_mini/                     # 50 real Vietnamese scenes + 3-level LQ + annotations
├── results/                               # Extracted JSON/CSV/Markdown/LaTeX evaluation tables
└── report/                                # ACL Short Paper (<= 4 main pages, English) LaTeX source
```

## Reproducing on Kaggle / Google Colab (GPU)

1. Open `notebooks/TAIR_Experiments_Colab.ipynb` on Kaggle (GPU T4 x2) or Google Colab (T4 / L4 / A100).
2. Run Cells 1–9 sequentially to reproduce all benchmarks (`Real-Text`, `K`-ablation, `VN-TAIR-Mini`), evaluation tables, and figures.
3. Compile `report/main.tex` on Overleaf (pdfLaTeX) with the bundled official ACL style files (`acl.sty`, `acl_natbib.bst`).
