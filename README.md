# Which Comparisons Should a Frozen Judge See? Posterior-Matched Selection vs. Low-Rank BT

**Authors:** Xiangyu Dong (`xdong73@stanford.edu`), Yicheng Zhang (`yicheng4@stanford.edu`)
**Course:** Stanford CS329H: Machine Learning from Human Preferences (Fall 2026)
**Repository:** `https://github.com/yicheng4/cs329h-project`

A lightweight, Colab-first code repository (no Git LFS, zero `NotImplementedError` stubs) containing our core CPU algorithm library (`bt_prefsel.py`), pure-JAX TPU/GPU embedding, judging, and persona-distillation engine (`jax_llm.py`, zero PyTorch/`transformers` dependency), a clean open-source reimplementation of the full experimental runner (`run_experiments.py`, supporting CPU `--smoke-test`, `--extract-embeddings`, standalone CPU `--bt-only` with paired permutation tests and E4 64-d Multi-Turn interactions, and full TPU/GPU execution), two runnable Google Colab notebooks with saved verified outputs, the two-mode paper reproduction script (`reproduce_paper.py`), and the complete **10-file flat `results/` bundle** (all 6 raw per-pair Parquet/NPZ/JSON caches archived from our internal TPU campaign runs, 3.83 MiB total, plus 4 audited `ROUND_HALF_UP` summary CSVs). *(The final NeurIPS 2025 manuscript and companion AI Tool Usage Report PDFs are submitted separately; `reproduce_paper.py` regenerates all LaTeX macros, tables, and vector PDF + PNG figures directly into `outputs/`.)*

---

## 1. Fastest Way to Run (Google Colab CPU)

Open `notebooks/01_quickstart_and_reproduce_paper.ipynb` directly in Google Colab (free CPU runtime; Cell 1 points to `https://github.com/yicheng4/cs329h-project.git` and supports local/Drive execution). **Every cell (Sections 0--4) runs end-to-end out of the box on CPU with zero external downloads:**

1. **Sections 0--2 (standalone CPU, ~4 s):**
   - Verifies all 6 mathematical invariants (`style9` strict antisymmetry, float64 Laplace stationarity, label-free `qproj` query-swap invariance, exact log-odds position-bias cancellation, probit routing monotonicity, and fair 1× user-macro / Holm-Bonferroni) in <1 s.
   - Runs the small-scale synthetic CPU quickstart (standalone BT, $K=4$ selection, and calibrated fusion/routing) in ~3.5 s.
2. **Sections 3--4 (`reproduce_paper.main()` + inline figures, ~10--12 s default full mode):**
   - **Out-of-the-box full raw-cache mode (`--mode auto` / `--strict-raw`, ~10--12 s, exit 0):** Automatically validates all 6 raw flat caches (`3.83 MiB`) committed in `results/` with explicit provenance separation:
     * **Recomputed directly from per-pair Parquets & `frozen_surrogates.npz`:** all 10,000-draw paired user-level sign-flip permutation tests and 10,000-draw user-cluster bootstrap 95% CIs (standalone BT, H1/H2a/H2b, `BT-32B`, `qproj` vs. `coreset`, 2-wt fusion, `Pop. BT + 0-shot` & `Pers-Pop + 0-shot`, Community Alignment / PersonalLLM 4-wt & `4-wt vs. 2-wt`, controlled PRISM ablations, $K=2/4$ sweeps, and depth stratifications), per-track positional flip rates, exact SVD style/semantic energy decompositions, live CPU Laplace timings, `outputs/generated/numbers.tex`, all 7 LaTeX tables, and all 4 vector PDF + 220-DPI PNG figures.
     * **Loaded from archived TPU summaries in `summary_tables.json`:** uncertainty routing curves/shares (exported Parquets omit posterior variance $v_{H,q}$), Turn-0 persona distillation audit (per-pair distillation Parquet not exported), within-step H3 Spearman correlations (with PRISM H3 archived from TPU logs), and PRISM 4-wt decomposed fusion (PRISM Parquets omit separate decomposed BT logit columns).
   - **Summary-CSV consistency check (`--mode summary`, ~2 s, exit 0):** Validates `results/table1_benchmarks.csv`--`table4_depth_stratification.csv` schema, uniform `ROUND_HALF_UP` parity against regenerated `outputs/generated/` LaTeX tables (or an external LaTeX manuscript directory via `--report-dir`), checks internal arithmetic invariants, benchmarks live Laplace latency, and regenerates CSV-driven figures (`fig1`, `fig3`, `fig4`).

To verify the **complete end-to-end experimental runner (`run_experiments.py`)**—exact data loaders, validation grid search, causal online prequential loops with `warmup_m`, real `other_user` wrong-user controls, all selectors ($K \in \{2,4\}$), H3 within-step Spearman, E4 64-d Multi-Turn prompt interactions, 7B distillation + polarity audit, fusion/routing (storing `var_q` in exported Parquets), and 10-file bundle export into `reproduce_paper.main(mode="full")`—run `python3 run_experiments.py --smoke-test` or **all 7 code cells** of `notebooks/02_end_to_end_jax_pipeline.ipynb` on CPU (<10 s).

---

## 2. Local Environment Setup & CLI Usage

Verified on Python 3.12 / 3.13 (compatible with Python 3.10+). Exact pinned CPU versions are in `requirements.txt`, and pure-JAX TPU/GPU dependencies are in `requirements-jax.txt` (zero PyTorch or `transformers`).

```bash
git clone https://github.com/yicheng4/cs329h-project.git
cd cs329h-project

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all 6 unit invariants + ~3.5 s synthetic CPU quickstart (standalone, no caches needed)
python3 bt_prefsel.py

# 2. Run complete end-to-end experimental pipeline smoke test on CPU (<10 s, exit 0)
#    Exercises grid search, prequential warmup_m loop, other_user controls, all selectors,
#    H3 Spearman, E4 64-d Multi-Turn interactions, distillation, fusion/routing, 10-file export,
#    validate_flat_bundle(..., check_csvs=True), and reproduce_paper.main(mode="full").
python3 run_experiments.py --smoke-test

# 3. Out-of-the-box full 10,000-draw raw-cache reproduction (~10-12 s on CPU, exit 0)
#    Auto-detects the 6 committed raw caches in results/ (3.83 MiB), recomputes all 10k-draw
#    Parquet permutation/bootstrap stats + exact SVD spectra, loads archived routing/distill/H3
#    summaries from summary_tables.json, and emits numbers.tex, 7 tables, and 4 figures.
python3 reproduce_paper.py

# 4. Fail-closed strict raw-cache mode (identical full run; exits 1 if any raw cache is missing)
python3 reproduce_paper.py --strict-raw

# 5. Fast summary-CSV verification (~2 s, exit 0; schema, invariants, ROUND_HALF_UP parity)
python3 reproduce_paper.py --mode summary

# 6. Extract precomputed <track>_embeddings.npz caches via Qwen3-Embedding-0.6B (optional one-time step)
python3 run_experiments.py --extract-embeddings --data-dir ./data_and_models --model-dir ./data_and_models --out-dir ./outputs/embeddings

# 7. Standalone CPU Role 1 BT pipeline (grid search, paired perm tests, E4 64-d MT; no TPU needed)
python3 run_experiments.py --bt-only --data-dir ./data_and_models --embeddings-dir ./outputs/embeddings --out-dir ./outputs/bt_only
```

*(Optional `reproduce_paper.py` flags `--study-dir`, `--out-dir`, `--report-dir`, `--n-perm`, and `--n-boot` allow running against any custom bundle, output directory, or external LaTeX manuscript directory without modifying source files.)*

For full TPU/GPU embedding extraction, 7B/32B judge scoring, and 7B persona distillation (`jax_llm.py`, `run_experiments.py`, and `notebooks/02_end_to_end_jax_pipeline.ipynb` — defaults to `--out-dir outputs/full_run` so committed `results/` caches are never overwritten):

```bash
pip install -r requirements-jax.txt
python3 run_experiments.py --data-dir ./data_and_models --model-dir ./data_and_models --out-dir ./outputs/full_run
```

`reproduce_paper.py` writes generated LaTeX tables (and `numbers.tex` in full mode) to `outputs/generated/` and regenerated vector `.pdf` + 220-DPI `.png` figures to `outputs/figures/` (`outputs/` is gitignored).

---

## 3. Repository Structure

```text
├── README.md                                   # Setup, Colab quickstart, provenance separation, seeds, licenses
├── LICENSE                                     # MIT License + third-party model & dataset attributions
├── .gitignore                                  # Python, Jupyter, LaTeX, macOS, and outputs/ ignores
├── requirements.txt                            # Pinned CPU dependencies (bt_prefsel, run_experiments, reproduce_paper, NB01)
├── requirements-jax.txt                        # Pure-JAX TPU/GPU dependencies (jax_llm.py, full run_experiments, NB02)
├── bt_prefsel.py                               # Single-file core CPU library (style9, low-rank BT, SVD decomposition,
│                                               #   Laplace, selectors, log-odds fusion/routing, stats, tests, quickstart)
├── jax_llm.py                                  # Pure-JAX TPU/GPU engine (streaming safetensors, Rust tokenizer,
│                                               #   Matryoshka 256-d Qwen3-0.6B, 2D DP×TP 7B/32B judge, KV-cached 7B distiller)
├── run_experiments.py                          # Clean open-source end-to-end experimental runner (--smoke-test, --extract-embeddings, --bt-only, full JAX)
├── reproduce_paper.py                          # Two-mode reproduction script (--mode auto|summary|full, --strict-raw)
├── notebooks/
│   ├── 01_quickstart_and_reproduce_paper.ipynb # Free CPU Colab (runs full 10k-draw raw-cache reproduction out of the box)
│   └── 02_end_to_end_jax_pipeline.ipynb        # Pure-JAX pipeline & Step 6 wired directly to run_experiments.py (zero stubs)
└── results/                                    # Complete 10-file flat results bundle (0 subdirectories, ~3.83 MiB raw caches)
    ├── prism_turn0_pairs.parquet               # [Committed, 1.07 MiB] PRISM Turn-0 per-pair judge & BT results (155,412 rows)
    ├── prism_multiturn_pairs.parquet           # [Committed, 0.97 MiB] PRISM Multi-Turn per-pair judge & BT results (177,450 rows)
    ├── community_alignment_pairs.parquet       # [Committed, 0.62 MiB] Community Alignment per-pair results w/ decomp logits (41,430 rows)
    ├── personalllm_pairs.parquet               # [Committed, 0.84 MiB] PersonalLLM per-pair results w/ decomp logits (65,600 rows)
    ├── frozen_surrogates.npz                   # [Committed, 75 KiB]   Frozen float64 (P, w0) surrogates across all 4 tracks
    ├── summary_tables.json                     # [Committed, 264 KiB]  All 34 archived run summary tables & 4 run_metadata dicts
    ├── table1_benchmarks.csv                   # [Committed, ROUND_HALF_UP] Benchmark regimes, r_eff, style energy, Pers./Pop. ratio
    ├── table2_main_accuracy.csv                # [Committed, ROUND_HALF_UP] Standalone BT, 32B selection, fusion, & routing accuracy
    ├── table3_distillation_audit.csv           # [Committed, ROUND_HALF_UP] PRISM Turn-0 unconstrained vs. Step 1/2 distillation audit
    └── table4_depth_stratification.csv         # [Committed, ROUND_HALF_UP] Within-benchmark history-depth stratification (Table 9)
```

> **Reproduction Provenance Separation (`reproduce_paper.py --strict-raw`):**
> 1. **Recomputed directly from per-pair Parquets & `frozen_surrogates.npz`:**
>    - All 10,000-draw paired user-level sign-flip permutation tests & 10,000-draw user-cluster bootstrap 95% CIs: standalone Population vs. Personalized BT, H1 (`coreset`/`qproj`/`semantic`/`fisher` vs. `random`), `qproj` vs. `coreset`, H2a (own vs. `other_user`), H2b (4-shot vs. `k0`), `BT - 32B`, 2-wt fusion (0-shot & 4-shot), `Pop. BT (r=0) + 0-shot` & `Pers - Pop + 0-shot` (via exact inversion of `bt_pop0_nll`), Community Alignment & PersonalLLM 4-wt fusion & `4-wt vs. 2-wt`, controlled PRISM ablations (embeddings-only vs. +9 style features; 7B vs. 32B swap), tight-budget $K=2$ vs. $K=4$ sweeps, and within-benchmark history-depth splits.
>    - Per-track positional flip rates (`p_win_orient1` vs. `p_win_orient2`), exact SVD singular-value spectra and `style9` energy shares from `frozen_surrogates.npz`, and live CPU Laplace MAP / coreset timing via `bt_prefsel.py`.
> 2. **Loaded from archived TPU summaries in `summary_tables.json`:**
>    - Uncertainty routing curves and call shares (the archived pair Parquets omit posterior predictive variance $v_{H,q}$; newly exported Parquets from `run_experiments.py` include `var_q`).
>    - Exploratory Turn-0 persona distillation audit & 81.8% unconstrained brevity audit (the per-pair distillation Parquet and raw 7B profile text corpus are not bundled).
>    - Within-step H3 Spearman correlations (CA/PL from `h3_within_step.csv` in `summary_tables.json`; PRISM T0/MT archived from TPU run logs; full live H3 computation is implemented in `run_experiments.compute_h3_within_step`).
>    - PRISM 4-wt decomposed fusion metrics (archived PRISM Parquets store 15 columns with combined `eta_bt_full` rather than separate decomposed BT logit columns; CA/PL Parquets store all 18 columns).
> 3. **Summary-CSV mode (`--mode summary`):** a lightweight CSV schema, arithmetic-invariant, and `ROUND_HALF_UP` table-parity check against regenerated `outputs/generated/` tables (or an external LaTeX manuscript directory via `--report-dir`), not raw statistical recomputation.
> 4. **Open-Source Runner vs. Archived TPU Caches:** `run_experiments.py` is a clean open-source reimplementation of the full pipeline (verified on CPU via `--smoke-test`, `--extract-embeddings`, and `--bt-only`), whereas the 6 committed files in `results/` were produced by internal TPU campaign scripts. Two minor schema differences exist (both handled automatically by `reproduce_paper.py`): (a) archived PRISM runs evaluated a small set of short-history users down to 4 revealed pairs (`131` Turn-0 / `158` Multi-Turn test pairs below nominal `warmup_m`), whereas `run_experiments.py` strictly enforces `warmup_m`; and (b) archived Parquets use legacy split names (`val_32b_k4`/`test_32b_k4`/`dev_32b_k4`/`eval_32b_k4`) and 4-digit step IDs (`ca_<annotator>_0010`, `pllm_dev_0000_0028`), whereas `run_experiments.py` emits canonical `val_k4`/`test_k4` splits, `ca_<annotator>_<conv>` / `pllm_val_0000_028` IDs, and per-query `var_q`.

---

## 4. Figure and Table Reproduction Mapping

All manuscript figures, tables, and `\rv{...}` LaTeX macros reproduce directly into `outputs/generated/` and `outputs/figures/` via `python3 reproduce_paper.py --strict-raw`:

| Manuscript Artifact | Generated Output (`outputs/` via `reproduce_paper.py`) | Provenance in `--strict-raw` | Primary Source Artifact(s) in `results/` |
| --- | --- | --- | --- |
| **Figure 1 (Posterior-Matched Selection Overview)** | `outputs/figures/fig1_architecture.{pdf,png}` | Live CPU Laplace timing | Conceptual schematic + live `bt_prefsel.py` timing |
| **Figure 2 (32B Selector Gains & SVD Spectra)** | `outputs/figures/fig2_selectors_spectra.{pdf,png}` | **Recomputed from raw** | All 4 `*_pairs.parquet` + `frozen_surrogates.npz` |
| **Figure 3 (Standalone BT vs. 32B, Fusion, Routing)** | `outputs/figures/fig3_fusion_routing.{pdf,png}` | Panel (a) Parquet-verified; Panel (b) **archived routing** | `*_pairs.parquet` + `summary_tables.json` (routing) |
| **Figure 4 (Distillation Bias Audit & Recovery)** | `outputs/figures/fig4_distillation_bias.{pdf,png}` | **Archived TPU summary** | `summary_tables.json` (`s3d_t0`, `s3d_fus`, `s3d_pol`) |
| **Table 1 (Benchmark Overview / Protocol)** | `outputs/generated/tab1_benchmarks.tex` | **Recomputed SVD `r_eff` & style energy** | `frozen_surrogates.npz`, `run_experiments.py` |
| **Tables 2 & 3 (32B Selection, Standalone BT, Fusion, Routing)** | `outputs/generated/tab2_unified_main.tex` | BT, selectors, 2-wt/Pop+0-shot **recomputed**; routing & PRISM 4-wt **archived** | All 4 `*_pairs.parquet` + `summary_tables.json` |
| **Table 5 (Controlled PRISM Ablations)** | `outputs/generated/tab5_ablations.tex` | **Recomputed from raw** | `prism_turn0_pairs.parquet`, `prism_multiturn_pairs.parquet`, `summary_tables.json` |
| **Table 6 (Tight-Budget $K = 2$ vs. $K = 4$ Sweep)** | `outputs/generated/tab6_k2_sweep.tex` | **Recomputed from raw** | `prism_turn0_pairs.parquet`, `personalllm_pairs.parquet`, `summary_tables.json` |
| **Table 8 (Complete NLL & Paired Contrasts)** | `outputs/generated/tab8_full_nll_contrasts.tex` | All 10k-draw paired tests **recomputed**; H3 & PRISM 4-wt NLL **archived** | All 4 `*_pairs.parquet` + `summary_tables.json` |
| **Table 9 (Within-Benchmark Depth Stratification)** | `outputs/generated/tab9_depth_strat.tex` | **Recomputed from raw** | All 4 `*_pairs.parquet` + `table4_depth_stratification.csv` |
| **All Numeric Macros (`\rv{...}`)** | `outputs/generated/numbers.tex` (226 keys) | **Recomputed from raw** (+ archived distillation/routing/H3) | All 6 raw caches + live `bt_prefsel.py` timing |

---

## 5. End-to-End Experimental Runner, Datasets, Models, Seeds, & Compute

`run_experiments.py`, `jax_llm.py`, and `notebooks/02_end_to_end_jax_pipeline.ipynb` implement the complete experimental pipeline (zero PyTorch/`transformers` runtime dependency, zero `NotImplementedError` stubs):
- **Benchmark Loaders & Exact Splits:** PRISM Turn-0 & Multi-Turn (`load_prism_pairs` preserving `if_chosen` ties `>=`, `split_prism_users` independent per-track 60/10/30 stratified by conversation count capped at 6, `seed=0`), Community Alignment (`load_community_alignment_pairs` English `<=1` turn/conv hashed-loser + `train/dev/200-eval` split), and PersonalLLM (`load_personalllm_pairs` 300/80/200 contested 10-RM `Dirichlet(0.18)` bottom-35% trajectories, `n_traj=48/84`).
- **Surrogate Grid Search, Causal Online Loops, & Controls:** `run_surrogate_grid_search` over $(r, \lambda_{w,\mathrm{sem}}, \lambda_{w,\mathrm{sty}}, \lambda_P)$ minimizing online prequential validation user-macro NLL; causal reveal loops using `warmup_m` (conversation reveal on Turn-0, turn reveal + dynamic inverse-turn weights on Multi-Turn, chronological step reveal on CA/PL); real pair-hashed `other_user` wrong-user controls; all selectors (`k0`, `other_user`, multi-seed `random`, `semantic`, `fisher`, `coreset`, `qproj`, `w0_surprise`) across $K \in \{2,4\}$; E4 64-d Multi-Turn prompt interactions (`append_prompt_interactions_64d`, 265-d -> 329-d); real H3 within-step Spearman (`compute_h3_within_step`); 2-wt / 4-wt / `Pop. BT + 0-shot` fusion and Laplace probit & scalar routing (storing `var_q` in exported Parquets); and pure-JAX 2D DP×TP 7B/32B A/B judging (`JAXPreferenceJudge`, pair-hashed `[A]/[B]/User preferred: A|B` demo slots, fail-closed on sequence-bucket overflow) + KV-cached 7B persona distillation (`JAXPersonaDistiller`, unconstrained / Step 1 count-grounded / Step 2 quality header + polarity audit).

- **Public Datasets:**
  - [`HannahRoseKirk/prism-alignment`](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment) (human text CC-BY-4.0, model outputs CC-BY-NC-4.0)
  - [`facebook/community-alignment-dataset`](https://huggingface.co/datasets/facebook/community-alignment-dataset) (CC-BY-4.0)
  - [`namkoong-lab/PersonalLLM`](https://huggingface.co/datasets/namkoong-lab/PersonalLLM) (CC-BY-4.0)
- **Open-Weights Models (all Apache-2.0):**
  - [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
  - [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
  - [`opencompass/CompassJudger-1-32B-Instruct`](https://huggingface.co/opencompass/CompassJudger-1-32B-Instruct)
- **Deterministic Seeds:** PRISM independent per-track 60/10/30 user split stratified by conversation count capped at 6 (`seed = 0`); fair 1× `random` baselines use seeds `0..4` (PRISM Turn-0) and `0..2` (PRISM Multi-Turn, Community Alignment, PersonalLLM); 10,000 paired sign-flip permutations and 10,000 user-cluster bootstrap draws use `seed = 0`; synthetic quickstart and `--smoke-test` use `seed = 0`.
- **Expected Runtime & Compute:**
  - `bt_prefsel.py` (6 invariant tests + synthetic quickstart): ~3.5 s on CPU.
  - `run_experiments.py --smoke-test` (all pipeline stages end-to-end on synthetic 4-track data + full `reproduce_paper` validation): <10 s on CPU.
  - `reproduce_paper.py` / Notebook 1 Sections 3--4: ~10--12 s on CPU in default full 10,000-draw raw-cache mode (~2 s in `--mode summary` CSV verification mode).
  - Notebook 2 (all 7 code cells including Step 5 dry-run + Step 6 live `run_experiments.run_smoke_test()`): <10 s on CPU (`RUN_FULL_BENCHMARK = False`).
  - Per-user CPU Laplace MAP inference: ~0.10--0.14 ms/user; greedy $K = 4$ selection: ~8--35 ms.
  - Full 10-run 7B/32B judge campaign: 1,733,951 unique cached prefills and 46,362 distilled profiles across 8--16 TPU v6e accelerators (~1.5--2.7 hours wall-clock per full 32B benchmark run).

---

## 6. Attribution and Licenses

- Original code in this repository is licensed under the MIT License (see `LICENSE`).
- Third-party models (`Qwen3-Embedding-0.6B`, `Qwen2.5-7B-Instruct`, `CompassJudger-1-32B-Instruct`) are Apache-2.0 licensed.
- Third-party datasets (PRISM, Community Alignment, PersonalLLM) are used under their respective CC-BY-4.0 / CC-BY-NC-4.0 research licenses.
