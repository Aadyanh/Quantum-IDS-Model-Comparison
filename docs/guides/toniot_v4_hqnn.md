# Subsystem Guide: V4 16-Qubit Hybrid QNN (`V4_HQNN_TONIOT`)

Load when modifying TON-IoT preprocessing, 16-qubit `QuantumLayer`, `HybridQNN`, `DataParallel` training, or `cudaq_worker.py`.

## 1. Execution Flow (`V4_HQNN_TONIOT/main.py`)

1. `sys.dont_write_bytecode = True`, seeds `np/torch` (`42`), `get_device()`, `selftest()` (`src/hybrid_model.py:149-161`, CPU-only check on `(9,2)` and `(4,1)` vs `_dense_reference`, `err < 1e-4`).
2. `load_and_preprocess_ton_iot(CFG)` (`src/preprocess.py:37-114`, calling `find_data_files()` at `10-34` unless `DATA_FILES` is set):
   - Globs `**/*.csv` in `data/` then `/kaggle/input`, dedupes by `(basename.lower(), size)`, keeps CSVs with `"label"` col, groups by exact column tuple, prefers group containing `"train_test"` in filename, picks largest total byte size, concatenates all CSVs in that group.
   - Drops `{"label", "type", "ts", "src_ip", "dst_ip", "src_port", "dst_port"}`. **No deduplication.**
   - Non-numeric cols with `>=95%` numeric-coercible values become numeric. Stratified 80/10/10 split (`21,105` test rows).
   - Train-only encoding: `<=15` uniques → one-hot (unseen → all-zeros); `>15` uniques → train frequency (unseen → `0`). `QuantileTransformer(uniform, n_quantiles<=1000)` on numeric+freq, concatenated with one-hot, clipped `[0,1]` `float32`.
3. `HybridQNN(input_dim, 16, 2, 64).to(device)` → `net = wrap_parallel(model, True)` (`nn.DataParallel` if `n_gpu > 1`).
4. `train_hybrid_model(model, net, ...)` (`src/train.py:12-81`): Moves full `Xtr, ytr` to `device`. `bs = min(256 * n_gpu_eff, len(Xtr))`, `EPOCHS=8`, `Adam(5e-3)`, `OneCycleLR(pct_start=0.15)`, `clip_grad_norm_(5.0)`, **unsmoothed** `pos_weight = (N - n_pos)/max(n_pos, 1) ≈ 0.3105`. Reloads lowest-val-loss `state_dict` into `model` in-place; writes `hybrid_qnn_model.pth` and `training_loss.txt` (train loss only).
5. `evaluate_model(net, ...)` (`src/evaluate.py:18-44`): Calls `predict(net, X, device, bsz=1024)`, tunes max-F1 threshold on val (`0.219`, shifted down by `pos_weight ≈ 0.31`), writes `final_results.txt` (**no `results.json`**, **no MCC**, **no per-attack breakdown**).
6. `generate_visualizations()` (5 PNGs) → `if CFG["CUDAQ_CHECK"]: verify_with_cudaq(model, Xte, device)`.

## 2. 16-Qubit Hybrid Architecture (`src/hybrid_model.py`)

- `fc1`: `Linear(F, 64) → ReLU → Linear(64, 16)` (or `Linear(F, 16)` if `HIDDEN=0`), followed by `torch.sigmoid` in `HybridQNN.forward()` (and separately in `cudaq_worker.py:60`).
- `QuantumLayer(16, 2)`: `complex64` statevector `(B, 65536)`.
  - Buffers: `finv` (`int64[65536]`, ~512 KB, CNOT chain `cx(0,1)..cx(14,15)`) and `zsign` (`float32[65536, 16]`, ~4 MB).
  - Parameters: `thetas (2, 2, 16)` = 64 angles (`RX`, `RZ`).
  - Forward: `RY(pi * x_i)|0>` encoding → per layer, fuses `RZ @ RX` per qubit, Kronecker-groups up to 4 adjacent qubits into `16×16` matrices (`_apply_group`), applies `psi.index_select(1, self.finv)` → `(|psi|^2) @ zsign`.
- `fc2`: `Linear(16, 1)` logits.
- **State ownership**: Unwrapped `model` owns optimizer, `state_dict`, and `verify_with_cudaq`; `net` (`DataParallel` or `model`) runs forward passes.

## 3. Gotchas & Hazards

1. **Evaluation OOM hazard (`src/hybrid_model.py:23`)**: `predict(..., bsz=1024)` ignores `CFG["BATCH_PER_GPU"]=256`. At 16q on 1 GPU, `1024 × 65536 × 8B = 512 MB` per statevector (>1 GB peak during matmul; 2-GPU `DataParallel` splits to 512/GPU).
2. **GPU-count-dependent training (`src/train.py:17-30`)**: Effective batch size (`256 * n_gpu`) and `OneCycleLR` steps scale with GPU count while `LR=5e-3` stays fixed. `DataParallel` also copies 4.5 MB of `finv`/`zsign` buffers per step.
3. **Undocumented `pos_weight ≈ 0.3105` (`src/train.py:25-27`)**: `pos_weight = (len(ytr) - n_pos) / max(n_pos, 1)` in `BCEWithLogitsLoss` downweights majority attacks (~76.3%), shifting logits down and driving the val-tuned max-F1 threshold (`src/evaluate.py:24-26`) to `0.219`. `V4_HQNN_TONIOT/README.md:44` omits this class weight.
4. **No deduplication on random split**: `src/preprocess.py` splits TON-IoT randomly without deduplicating or respecting `ts`.
5. **Silent NaN-to-attack coercion (`src/preprocess.py:46-49`)**: A single `NaN` in numeric `label` upcasts the column to `float64`, turning `0` into `"0.0"`, which fails `isin(["0","normal","benign"])` and flips **all** rows (both `NaN` and normal `0.0`) to `1`.
6. **NaN-loss reload crash (`src/train.py:69-75`)**: If all epochs produce `NaN` val loss, `best["state"]` remains `None` → `load_state_dict(None)` raises `TypeError`.
7. **CUDA-Q worker quirks (`src/cudaq_worker.py:54-82`)**: Always writes `results/cudaq_check.npz` + `results/cudaq_verify_run.py` (committed to repo) even when `cudaq` is absent; ignores nonzero `returncode` if any stdout line starts with `"CUDA-Q target"`; mislabels 900s timeout as `"skipped (...)"` (`77-78`); compares against `float32`-computed `ref` cast to `float64` (`58-65`).
8. **Minor bugs**: Unclamped sigmoid (`evaluate.py:20`); unclosed Matplotlib figs (`visualize_data.py:8-10`); unused `cfg` param (`evaluate.py:18`); `selftest()` runs CPU-only; `V4_HQNN_TONIOT/README.md:68` says "Dataset section below" when it's above.
