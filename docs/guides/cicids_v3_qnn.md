# Subsystem Guide: V3 Amplitude QNN (`V3_QNN_CICIDS2017`)

Load when modifying CICIDS2017 cleaning/loading, amplitude-encoded QNN, or V3 training/evaluation.

## 1. Execution Flow (`V3_QNN_CICIDS2017/main.py`)

1. `get_device()` + `selftest()` (`src/quantum_model.py:7-13, 126-139`): Verifies `(n=6, L=4)` and `(n=4, L=2)` on CPU against NumPy `complex128` `_dense_reference` (`err < 1e-4`).
2. `load_dataset(CFG)` (`src/preprocess.py:60-98`, calling `find_data_files()` at `36-57` unless `DATA_FILES` is set): Globs `**/*.parquet` then `**/*.csv` in `data/` and `/kaggle/input`, dedupes by `(basename.lower(), size)`, keeps files with a `label` column (case-insensitive, stripped). Strips column whitespace, deduplicates duplicate column names (`_unique`, e.g. `Fwd Header Length.1`), uppercases `Label`, optional `drop_duplicates()` + optional stratified `MAX_SAMPLES` (`79-82`), drops 13 metadata cols (`label`, `flow id`, IPs, ports, `timestamp`, `ts`, `type`), coerces to `float32`, maps `~np.isfinite` → `0.0`.
3. `split_dataset()` (`src/split_data.py:9-37`): Stratified 80/10/10 split on **binary `y`** → `select_features()` (RF `n=50` on ≤100k train rows; writes 3 feature-importance PNGs) → signed log `sign(A)*log1p(|A|)` → train min-max clipped to `[0, 1]` → zero-pad to `2**N_QUBITS` (64) → row-wise L2 norm (norm `< 1e-8` → uniform `1/sqrt(dim)`). Saves `results/preprocess.npz` (`features`, `mn`, `mx`).
4. `train_qnn()` (`src/train_qnn.py:13-84`): Moves full `Xtr` (~457 MB) & `Xva` (~57 MB) to `device`. 3 restarts (`torch.manual_seed(SEED+r)`), 30 ep, `bs=8192` (tail batch dropped), `Adam(0.05)` + `OneCycleLR(pct_start=0.15)`, `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))`, 120-min wall budget. Selects best checkpoint by **lowest val weighted BCE loss**. Writes `qnn_model.pth`, `optimized_theta.npy`, `training_loss.txt`.
5. `evaluate_model()` (`src/evaluate.py:19-57`): Batched `predict` (`bsz=65536`), NumPy sigmoid, max-F1 threshold on val (`0.6275` in saved run), evaluates at `0.5` and `thr` + per-class rates. Writes `final_results.txt` and `threshold.npz` (**no `results.json`**, **no MCC**).
6. `generate_visualizations()` (`src/visualize_data.py:13-78`): Writes 5 PNGs.

## 2. Quantum Model (`src/quantum_model.py:16-76`)

- 6 qubits ($2^6=64$ amplitudes), `torch.complex64`, real L2-normalized amplitude encoding.
- 4 layers: per-qubit `U = RZ @ RY @ RX` Kronecker-producted to `64×64` `Ug`, then linear CNOT chain `cx(0,1)..cx(4,5)` via `finv`.
- Builds full `64×64` unitary `R` once per batch: `out = x.to(R.dtype) @ R`, `probs = real^2 + imag^2`, `<Z0> = probs @ z0`, `nn.Linear(1,1)` head (init `w=3.0, b=0.0`). Total: **74 params** (72 angles + 2 head).
- **No CUDA-Q verification** in V3 (uses `_dense_reference` `selftest()` only).

## 3. Gotchas & Bugs

1. **Windows `UnicodeEncodeError` (`src/evaluate.py:49-50`)**: `open(..., "w")` at line 50 lacks `encoding="utf-8"`. CICIDS2017 `Web Attack` labels contain `\ufffd` (`EF BF BD`), crashing on Windows `cp1252`.
2. **Truncated loss history (`src/train_qnn.py:64-66, 82`)**: `best["hist"]` deep-copies `hist` *at the best-val epoch*, so if best epoch `< EPOCHS`, `training_loss.txt` and `training_loss.png` stop early.
3. **`None` state reload crash (`src/train_qnn.py:34-35, 76`)**: If `TIME_BUDGET_MIN <= 0`, `N_RESTARTS == 0` / `EPOCHS == 0`, or every epoch yields non-finite val loss, `best["state"]` stays `None` → `load_state_dict(None)` crashes.
4. **Silent `pyarrow` failure (`src/preprocess.py:24-25, 49-56`)**: Missing `pyarrow` is swallowed inside `try/except`, silently skipping `.parquet` files (raising a misleading `FileNotFoundError` if no valid CSVs exist).
5. **Broken empty-threshold guard (`src/evaluate.py:29-30`)**: `np.argmax(f1s[:-1])` runs *before* `if len(th_) else 0.5`.
6. **Residual leakage & rare-class unstratified split**: `drop_duplicates()` runs before dropping ID/timestamp columns (`src/preprocess.py:73, 86-88`), and `split_data.py:16-17` stratifies on binary `y` only (leaving `HEARTBLEED` n=1, `SQL INJECTION` n=2 unstratified).
7. **Positive-orthant amplitudes**: Min-max `[0,1]` after signed-log forces all state amplitudes ≥ 0.
8. **Minor bugs**: Unclamped sigmoid `1/(1+np.exp(-z))` (`evaluate.py:22`); unclosed Matplotlib figs (`visualize_data.py:8-10`); hardcoded `"top_64_features.png"` (`src/preprocess.py:113`) ignores `N_QUBITS`; no global `np.random.seed` in `main.py`; unused `math` import (`quantum_model.py:1`) and unused `cfg` args (`evaluate.py:19`, `visualize_data.py:13`).
