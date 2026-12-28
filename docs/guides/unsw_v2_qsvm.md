# Subsystem Guide: V2 Primal QSVM (`V2_QSVM_UNSW`)

Load when modifying UNSW-NB15 loading, primal quantum kernel SVM, scale search, or V2 artifacts.

## 1. Execution Flow (`V2_QSVM_UNSW/main.py`)

1. `load_dataset()` (`src/preprocess.py:39-82`, calling `find_files()` at `24-36`): Globs `**/UNSW-NB15_[0-9]*.csv` in `data/` then `/kaggle/input`, dedupes paths by `(basename, size)`, strips embedded header rows (`srcip == "srcip"`). Reads 48 headerless cols (`COLUMN_NAMES`), drops `["srcip", "dstip", "attack_cat", "label", "Stime", "Ltime"]` → 39 numeric (`float32`, NaN/inf→0) + 3 categorical (`proto`, `service`, `state`). Dedupes rows on all cols except `("srcip", "dstip", "Stime", "Ltime", "attack_cat")` (`DROP_DUPLICATES=True`, ~2.05M rows remain, 4.33% attack).
2. `split_dataset()` (`src/split_data.py:9-45`): Stratified 70/15/15 split on binary `y`. Train-only smoothed target encoding (`m=20`) for `proto/service/state` → `*_rate`. RF (`n=50`, 100k train subsample) selects top 6 features (`service_rate`, `is_sm_ips_ports`, `state_rate`, `dbytes`, `sttl`, `Dintpkt`). Scales via `log1p(max(x, 0))` → train min-max `[0, 1]`. Writes `results/preprocess.npz` (`features`, `mn`, `mx`).
3. `train_all(D, device)` (`src/train_qsvm.py:67-82`): Sweeps `ENC_SCALES=[0.5, 1.0, 1.5]` × 30 ep (best by val PR-AUC; `scale=1.5` wins), then trains `LinearSVM` and `MLP 64-64` if `RUN_BASELINES=True`.
4. `evaluate_all()` (`src/evaluate.py:32-71`): Tunes max-F1 threshold on val scores, evaluates test at tuned and `0.0` thresholds, writes `results/final_results.txt` and `results/results.json` (`tuned`, `default`, and `history`).
5. Post-eval (`main.py:42-48`): `generate_visualizations()` (8 PNGs) → saves `qsvm.pt` → if `CUDAQ_CHECK`, runs `cudaq_check(qsvm, D["Xte"])` (writes `results/kernel_check.npz`) → appends CUDA-Q status line to `final_results.txt`.

## 2. Primal QSVM & Training (`src/quantum_kernel.py`, `src/train_qsvm.py`, `src/baselines.py`)

- **Feature map**: 6-qubit **product state** (no entanglement): `ang = pi * scale * x`, Kronecker product of `[cos(ang/2), sin(ang/2)]` → `phi(x) ∈ R^{64}`.
- **Fidelity kernel in primal form**: $K(x, x') = (\phi(x)\cdot\phi(x'))^2$. `QSVM` parameterizes $f(x) = \phi(x)^T W_{\text{sym}} \phi(x) + b$ with $W_{\text{sym}} = \frac{1}{2}(W + W^T)$ (`W: (64,64)`, `b: ()`, 4,097 params; RKHS `l2() = ||W_sym||_F^2`), avoiding $O(N^2)$ Gram matrix.
- **Optimization**: `Adam(0.05)` + `OneCycleLR(pct_start=0.1)`, `bs=8192` (tail batch dropped each ep), `L2=1e-6`, `w_pos = sqrt(neg/pos) ≈ 4.70`.
  - `QSVM` & `LinearSVM`: weighted hinge loss + `0.5 * L2 * model.l2()`.
  - `MLP 64-64`: `BCEWithLogitsLoss(pos_weight=w_pos)`, **no L2** (undocumented in `V2_QSVM_UNSW/README.md:72`).

## 3. Gotchas & Dead Code

1. **Saved artifacts cannot run inference on raw data**: `qsvm.pt` stores only `W, b` (missing `scale=1.5` and `n_qubits=6` — loading into default `QSVM()` silently uses `scale=1.0`). `preprocess.npz` omits target-encoding lookup tables for `service_rate` and `state_rate`.
2. **Extreme negative thresholds**: Tuned thresholds are `-1.0536` (QSVM) and `-8.8103` (MLP) because `w_pos ≈ 4.7` underweights positives vs 22:1 imbalance; default `score >= 0` recall collapses (`0.389` QSVM).
3. **Deduplication retains label conflicts**: `src/preprocess.py:59-60` keeps `label` (and `sport`/`dsport`) in dedup subset, so identical features with conflicting labels survive.
4. **Dead code**: `qsvm_kernel()` (`src/quantum_kernel.py:40-47`) and `MLP.l2()` (`src/baselines.py:21-22`) are never called.
5. **Doc & minor bugs**: `V2_QSVM_UNSW/README.md:14` misspells dir as `V2_QSVM_UNSWNB15/`. `main.py:44` and `src/visualize_data.py:68-74` assume first dict entry is QSVM. `train_all` shares global RNG across scales/baselines, so toggling `ENC_SCALES` shifts downstream baseline seeds. `main.py:25` prints trailing `" | "` on CPU.
