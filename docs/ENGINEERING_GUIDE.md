# Quantum-IDS-Model-Comparison — Engineering Guide

> **Repo history**: Single-commit repo (`517e72a`, 0 PRs/issues). Forensics below come from V1→V5 drift, saved `results/` artifacts, and code-vs-README audits.
> **Path shorthand**: `V1`=`V1_QNN_NSLKDD`, `V2`=`V2_QSVM_UNSW`, `V3`=`V3_QNN_CICIDS2017`, `V4`=`V4_HQNN_TONIOT`, `V5`=`V5_Classical_SVM_NSLKDD`.

## 1. Architecture & Module Responsibilities

Five **self-contained, non-shared** pipelines (`V1`–`V5`), each with `main.py`, `src/`, and committed `results/` (no shared package; datasets untracked).

| ID | Dir | Dataset & Split | Model / Backend | Entry Point | Subsystem Guide |
|---|---|---|---|---|---|
| V1 | `V1_QNN_NSLKDD/` | NSL-KDD (85/15 + official `KDDTest+`) | 8q real orthogonal QNN (`256×256`), PyTorch | `V1/main.py` | `docs/guides/nslkdd_v1_v5.md` |
| V2 | `V2_QSVM_UNSW/` | UNSW-NB15 (70/15/15 deduped) | 6q primal fidelity QSVM (`W∈R^{64×64}`), PyTorch | `V2/main.py` | `docs/guides/unsw_v2_qsvm.md` |
| V3 | `V3_QNN_CICIDS2017/` | CICIDS2017 (80/10/10 deduped) | 6q complex amplitude QNN (`64×64`), PyTorch | `V3/main.py` | `docs/guides/cicids_v3_qnn.md` |
| V4 | `V4_HQNN_TONIOT/` | TON_IoT (80/10/10, **no dedup**) | 16q Hybrid QNN (`fc1→Q→fc2`), PyTorch `DataParallel` | `V4/main.py` | `docs/guides/toniot_v4_hqnn.md` |
| V5 | `V5_Classical_SVM_NSLKDD/` | NSL-KDD (identical code to V1) | `sklearn.svm.SVC` (RBF) + `LinearSVC` (CPU) | `V5/main.py` | `docs/guides/nslkdd_v1_v5.md` |

Cross-cutting simulator & CUDA-Q guide: `docs/guides/cudaq_and_simulators.md`.

### Standard Module Layout per Pipeline
- `src/config.py`: `BASE_DIR`, `RESULTS_DIR`, `LOCAL_DATA_DIR` anchored to `__file__` (CWD-independent); **calls `os.makedirs(RESULTS_DIR, exist_ok=True)` at import time**. Holds `CFG` dict (no CLI args in `main.py`).
- `src/preprocess.py`: Recursive dataset discovery (`LOCAL_DATA_DIR`, then `CFG["DATA_DIR"]='/kaggle/input'`), schema normalization, cleaning.
- `src/split_data.py` (V1, V2, V3, V5; merged into `preprocess.py` in V4): Stratified splits, train-only encoding/RF selection/scaling.
- Models: `quantum_encoder.py` + `quantum_classifier.py` + `objective.py` (`scores`, `feature_influence`) (V1); `quantum_kernel.py` (V2); `quantum_model.py` (V3); `hybrid_model.py` (V4); none (V5 uses `sklearn`). Baselines: `src/baselines.py` (V1, V2 only).
- Training: `train_binary.py` (V1), `train_qsvm.py` (V2), `train_qnn.py` (V3), `train.py` (V4), `train_svm.py` (V5).
- Eval & plots: `src/evaluate.py`, `src/visualize_data.py`.
- CUDA-Q check: `src/cudaq_verify.py` (V1, V2 standalone CLI), `src/cudaq_worker.py` (V4 writes+runs `results/cudaq_verify_run.py`), absent in V3/V5.

### Dependencies & State Ownership
- `requirements.txt` (unpinned): `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pyarrow`, `torch`; optional `# cuda-quantum-cu12`. V5 never imports `torch`. Windows `pip install torch` defaults to CPU wheels; V1–V4 silently fall back to CPU.
- **State flow**: `main.py` prepends its own dir to `sys.path` (`from src.*` collides if multiple versions load in one Python process). `D` dict (V1/V2/V5) or tuple (V3/V4) holds splits; V1–V4 move full `Xtr` to `device` upfront (`train*.py`).
- **`final_results.txt` writer ownership**: `main.py` (V1, V5), `evaluate.py` (V3, V4), `evaluate.py` + appended in `main.py` (V2). `results.json` exists only in V1, V2, V5.

---

## 2. Core User-Facing Workflows (End-to-End)

### A. Run Any Pipeline (`python <Vx>/main.py`)
1. **Init**: `main.py` prepends dir to `sys.path`, seeds RNG (`SEED=42`, except V3 seeds locally in split/train rather than `main.py`), picks `device` (V1–V4; V5 is CPU-only). V3/V4 run CPU `selftest()` vs NumPy `complex128` `_dense_reference` before loading data.
2. **Load & Split**: `load_dataset()` (`load_and_preprocess_ton_iot` in V4) globs `<Vx>/data` then `/kaggle/input` → `split_dataset()` / `get_split()` fits encoders, RF feature selector, and scalers on train split only.
3. **Train**:
   - V1 (`train_binary.train_all`): 3 restarts × 60 ep, `Adam(0.02)+OneCycleLR`, `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))`, best by **val PR-AUC**.
   - V2 (`train_qsvm.train_all`): sweeps `ENC_SCALES=[0.5,1.0,1.5]` × 30 ep, `Adam(0.05)+OneCycleLR`, weighted hinge+L2 (`MLP` uses BCE, no L2), best by **val PR-AUC**.
   - V3 (`train_qnn.train_qnn`): 3 restarts × 30 ep, `Adam(0.05)+OneCycleLR`, weighted BCE, best by **lowest val loss**.
   - V4 (`train.train_hybrid_model`): 1 run × 8 ep, `Adam(5e-3)+OneCycleLR`, **unsmoothed** `pos_weight=neg/pos` (~0.31), `clip_grad_norm_(5.0)`, `DataParallel`, best by **lowest val loss**.
   - V5 (`train_svm.train_models`): RBF `SVC(C=1, gamma0)` + 30k-subsample 3×4 grid search by **val PR-AUC** + refit best + `LinearSVC`.
4. **Evaluate & Persist**: `evaluate_all()` / `evaluate_model()` tunes max-F1 threshold on val `precision_recall_curve`, evaluates test at tuned and default (`0.0` logit/score or `0.5` prob), writes `final_results.txt` (+ `results.json` in V1/V2/V5), plots PNGs via `generate_visualizations()`, saves checkpoints (V1–V4).
5. **CUDA-Q Cross-Check (V1, V2, V4)**: Writes `.npz` reference (`circuit_check.npz` / `kernel_check.npz` / `cudaq_check.npz`), spawns subprocess to compare exact PyTorch sim vs `cudaq`.

### B. Verify Circuit Against CUDA-Q Manually
- V1: `python V1_QNN_NSLKDD/src/cudaq_verify.py V1_QNN_NSLKDD/results/circuit_check.npz`
- V2: `python V2_QSVM_UNSW/src/cudaq_verify.py V2_QSVM_UNSW/results/kernel_check.npz`
- V4: `python V4_HQNN_TONIOT/results/cudaq_verify_run.py V4_HQNN_TONIOT/results/cudaq_check.npz`

---

## 3. Conventions & Architectural Decisions

1. **Exact PyTorch simulation over SDK training**: V1–V4 train via exact PyTorch statevector/unitary ops + autograd (no parameter-shift). `cudaq` runs strictly in an isolated subprocess to avoid PyTorch/CUDA-Q LLVM runtime conflicts.
2. **Prefix-XOR CNOT permutation (`finv`)**: Linear CNOT chains `cx(0,1)..cx(n-2,n-1)` precompute inverse basis permutation `finv` (MSB = qubit 0; `finv[y] = xs`) and apply via `index_select(1, self.finv)`.
3. **Train-only fitting**: Target encoders (V1/V2/V5), RF selectors (V1/V2/V3/V5), scalers/QuantileTransformer (V1–V5), and F1 threshold tuning (V1–V5) fit on train/val only; test is untouched.
4. **Config-driven, no CLI flags**: All knobs live in `<Vx>/src/config.py:CFG`. Keep `main.py` CWD-independent via `__file__`.
5. **No cross-version imports**: Each `Vx` is standalone; mirror shared NSL-KDD fixes in both `V1_QNN_NSLKDD` and `V5_Classical_SVM_NSLKDD`.

---

## 4. Non-Obvious Gotchas & Historical Forensics

1. **CRITICAL — `classnum` leakage (V1 saved = CONTAMINATED; V5 saved = CLEAN; BOTH codebases have the bug)**: `V1/src/preprocess.py:50` & `V5/src/preprocess.py:50` omit `"classnum"` (Kaggle parquet's 0–21 difficulty score) from `DROP_EXTRA = ["difficulty", "difficulty_level", "score"]`. **V1 saved results** (`V1/results/final_results.txt:40`) leaked `q5: classnum` (29.1% MLP sensitivity); **V5 saved results** (`V5/results/feature_importance.png`) are **clean** (8 non-`classnum` features) — V1 vs V5 saved metrics used different features. UNB headerless `KDDTrain+.txt` renames col 42 to `"difficulty"` and drops it.
2. **Root `README.md:64` factually wrong about V1**: Calls V1 a "product-state circuit". False: V2 is a product state, but V1 applies `N_LAYERS+1 = 5` CNOT chains (`V1/src/quantum_classifier.py:43-53`) creating entangled 256-dim states.
3. **Causal disconnection in V1 `QNN original-style`**: Unidirectional `cx(0,1)..cx(6,7)` with 2 layers + `mean(<Z0..Z3>)` leaves `q6, q7` outside the backward light cone (`influence_pct ~ 1e-6%`).
4. **Saved V2 artifacts cannot score raw data**: `V2/results/qsvm.pt` omits `scale=1.5` and `n_qubits=6` (default `QSVM()` uses `scale=1.0`); `V2/results/preprocess.npz` omits target-encoding maps for `service_rate` (#1) and `state_rate` (#3).
5. **V4 evaluation OOM, `pos_weight`, & GPU-dependent schedule**: `V4/src/hybrid_model.py:23` hardcodes `predict(..., bsz=1024)` (512 MB statevector at 16q on 1 GPU, >1 GB peak) ignoring `BATCH_PER_GPU=256`. `V4/src/train.py:25-27` uses unsmoothed `pos_weight ≈ 0.3105` (driving val threshold down to `0.219`). `V4/src/train.py:17-30` scales `bs` and `OneCycleLR` steps by `n_gpu` at fixed `LR=5e-3`.
6. **V4 no deduplication & `NaN` label trap**: `V4/src/preprocess.py` splits TON_IoT randomly without deduplicating; a single `NaN` in numeric `label` (`src/preprocess.py:46-49`) upcasts `0`→`"0.0"`, flipping **all** normal rows to `1`.
7. **V3 Windows `cp1252` crash**: `V3/src/evaluate.py:50` writes `final_results.txt` without `encoding="utf-8"`; CICIDS2017 `Web Attack` labels contain `\ufffd`.
8. **Non-fatal `cudaq` fallback leaves artifacts**: `CUDAQ_CHECK=True` in V1/V2/V4 writes `*.npz` (and `V4/results/cudaq_verify_run.py`) before spawning subprocess; missing `cudaq` logs `"not run"` / `"skipped"`. All three hardcode `3.14159265359` instead of `math.pi`.
9. **Dict-order coupling**: `V1/main.py:44`, `V2/main.py:44`, and `V1/V2/V5 src/visualize_data.py` use `next(iter(models/runs.values()))` assuming key 0 is the primary model (V5 intentionally plots the un-tuned `C=1` SVM).
10. **Shared minor bugs**: Tail mini-batch dropped per epoch in V1–V4 (`len(Xtr) // bs`); unclamped `1/(1+np.exp(-z))` in V3 (`evaluate.py:22`) & V4 (`evaluate.py:20`); unclosed Matplotlib figs in V3/V4 (`visualize_data.py:8-10`); `V5/src/split_data.py:47-49` prints `"qubit"` labels.

---

## 5. Task-to-Code Map

| Task | Guide | Start Here | Must Change Together | Verification |
|---|---|---|---|---|
| Fix NSL-KDD `classnum` leakage | `nslkdd_v1_v5.md` | `V1_QNN_NSLKDD/src/preprocess.py:50` | `V5_Classical_SVM_NSLKDD/src/preprocess.py:50` | Confirm `"classnum"` absent from `sel_names` & `final_results.txt` |
| Change V1/V3/V4 circuit ansatz | `cudaq_and_simulators.md` | `V1/src/quantum_classifier.py`, `V3/src/quantum_model.py`, `V4/src/hybrid_model.py` | V1: `src/cudaq_verify.py`; V3/V4: `_dense_reference` + `selftest()` in same file; V4: `src/cudaq_worker.py` `CHECK_SCRIPT` | Run `selftest()` (V3/V4) or `cudaq_verify` (V1/V4); check `err < 1e-4` |
| Make V2 checkpoint runnable on raw data | `unsw_v2_qsvm.md` | `V2_QSVM_UNSW/src/split_data.py:42`, `V2_QSVM_UNSW/main.py:44-45` | Save target-encoding dicts in `preprocess.npz`; save `{"state_dict", "scale", "n_qubits"}` in `qsvm.pt` | Reload artifacts on held-out CSV and match `scores()` output |
| Add/modify dataset loader | `<pipeline>.md` | `<Vx>/src/preprocess.py` | `<Vx>/src/config.py` (`DATA_DIR`; `DATA_FILES` in V3/V4), `<Vx>/src/split_data.py` (in `preprocess.py` for V4) | Verify split shapes, zero NaN/inf, no ID/label cols (`sel_names` in V1–V3/V5) |
| Change metrics or JSON export | `<pipeline>.md` | `<Vx>/src/evaluate.py` | `<Vx>/main.py` (V1/V5 JSON filter), `<Vx>/src/visualize_data.py` | Inspect `final_results.txt`, `results.json`, `evaluation_metrics.png` |
| Tune training hyperparams | `toniot_v4_hqnn.md` / `<pipeline>.md` | `<Vx>/src/config.py:CFG` | V4: check `predict(bsz=...)` in `V4/src/hybrid_model.py:23` if changing `N_QUBITS`/`BATCH_PER_GPU` | Check val curve & `training_loss.txt`/`results.json` |
| Fix V3/V4 eval/plot bugs | `cicids_v3_qnn.md`, `toniot_v4_hqnn.md` | `V3/src/evaluate.py:22,50`, `V4/src/evaluate.py:20`, `V3,V4/src/visualize_data.py:8-10` | Add `encoding="utf-8"`, `plt.close()`, `scipy.special.expit` or clipped sigmoid | Run on Windows `cp1252`; verify zero `RuntimeWarning` & 0 open figs |
