# Subsystem Guide: NSL-KDD Pipelines (`V1_QNN_NSLKDD` & `V5_Classical_SVM_NSLKDD`)

Load when modifying NSL-KDD preprocessing, V1 QNN, V5 Classical SVM, or comparing V1 vs V5.

## 1. Shared Pipeline & Drift Map

`V1_QNN_NSLKDD/src/preprocess.py` and `V5_Classical_SVM_NSLKDD/src/preprocess.py` are **byte-identical**.
`split_data.py` differs only at line 11 (`CFG["N_QUBITS"]` vs `CFG["N_FEATURES"]`) — V5 still prints `Top {nq} features selected (qubit order):` / `qubit {r}:` (`V5_Classical_SVM_NSLKDD/src/split_data.py:47-49`).

### Input Discovery & Schema (`src/preprocess.py`)
- Searches `[LOCAL_DATA_DIR, CFG["DATA_DIR"], "/kaggle/input"]` (duplicates `/kaggle/input` when `DATA_DIR == "/kaggle/input"`, line 31) root-first, then `parquet > txt > csv` within each root.
- Matches basenames with `r"kddtrain[+_]?\.(parquet|txt|csv)"` and `r"kddtest[+_]?\.(parquet|txt|csv)"` (`KDDTrain+_20Percent.txt` will not match).
- Auto-detects header: if token 0 parses as `float`, assumes `header=None`. Assigns 43-col `COLUMN_NAMES` only if `"src_bytes"` absent and `ncols in (42, 43)`.
- Picks label col from `LABEL_ALIASES` by max `nunique()`, drops all `LABEL_ALIASES` + `DROP_EXTRA = ["difficulty", "difficulty_level", "score"]` (line 50). Non-zero numeric labels become `"attack_<val>"` (`0` → `"normal"`), breaking `ATTACK_FAMILY` lookup so all attacks map to `"Other"`.
- Aligns test via `te.reindex(columns=tr.columns)` (silently fills missing test cols with `NaN` → `0.0` / `"nan"`).

### Split & Feature Engineering (`src/split_data.py`)
- Stratified 85/15 train/val split of `KDDTrain+` by `ATTACK_FAMILY` (fallback to binary `_y` if any family < 2). Official `KDDTest+` untouched (22,544 rows, 17 unseen attack types).
- Categoricals (`protocol_type`, `service`, `flag`): train-only smoothed target encoding `(pos + 20*prior)/(cnt + 20)`.
- Top 8 features via `RandomForestClassifier(n_estimators=100, random_state=42)` on all 107,077 train rows.
- Scaling: `np.log1p(np.maximum(A[:, sel], 0))` (applied even to `[0,1]` rate features) → train min-max `[0, 1]` `float32`.

## 2. V1 Quantum Classifier (`V1_QNN_NSLKDD`)

- **Encoding (`src/quantum_encoder.py:5-11`)**: `angle_encode(x)` builds product state $\bigotimes_{i=0}^{7} R_Y(\pi x_i)|0\rangle \in \mathbb{R}^{256}$ (qubit 0 = MSB).
- **Ansatz (`src/quantum_classifier.py:12-62`)**: Real orthogonal $256\times256$ matrix `build_R()` = `L` blocks of `[CNOT chain cx(0,1)..cx(6,7) via finv, RY(theta[l]) via Kronecker Ug]` + final CNOT chain (line 53). `out = angle_encode(x) @ R`, `<Z_i> = (out*out) @ zs`.
  - **QNN improved** (`n_layers=4`, `readout="all"`): `theta(4,8)` + `Linear(8,1)` = 41 params.
  - **QNN original-style** (`n_layers=2`, `readout="mean4"`): `theta(2,8)` + `Linear(1,1)` on `mean(Z0..Z3)` (init `w=3, b=0`) = 18 params.
- **Baselines (`src/baselines.py`)**: `Logistic(8)` (9 params), `MLP(8)` `8→64→64→1` (4,801 params).
- **Training (`src/train_binary.py`)**: `Adam(0.02)` + `OneCycleLR(pct_start=0.1)`, 60 ep, `bs=2048` (drops 581 tail rows/ep), `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))`. 3 restarts for QNNs, 1 for baselines. Best epoch & restart picked by **val PR-AUC**.
- **Evaluation (`src/evaluate.py`, `src/objective.py`)**: Max-F1 threshold on val logits; reports tuned & default (`logit>=0`) test metrics, per-family + Seen/Novel detection, and `feature_influence` (% share of `mean(|d logit / dx_i|)` on **first 5,000 rows of `Xva`**, not `Xte`).
- **Artifacts**: `qnn_improved.pt` (`state_dict`), `optimized_theta.npy`, `circuit_check.npz`, `final_results.txt`, `results.json` (omits `test_default`), 10 PNGs.

## 3. V5 Classical SVM (`V5_Classical_SVM_NSLKDD`)

- **Training (`src/train_svm.py`)**:
  - Manually computes `gamma0 = 1.0 / (Xtr.shape[1] * Xtr.var())` in `float32`.
  - Always fits `SVC(kernel="rbf", C=1.0, gamma=gamma0, cache_size=2000)`.
  - Grid search (`SEARCH=True`): 30k train subsample, `C ∈ [1,10,100]` × `gamma ∈ [0.5,1,2,4]*gamma0`, scored by **full-val PR-AUC** (`decision_function`). Refits best (`C=100, 2x scale`) on full 107k train only if `best != (1.0, 1.0)`.
  - Fits `LinearSVC(C=1.0, dual=False, max_iter=5000)` if `RUN_LINEAR=True`.
- **Artifacts**: No model checkpoint saved! Writes `final_results.txt`, `results.json` (omits `test_default`), 9 PNGs.
- **Timing quirk (`V5_Classical_SVM_NSLKDD/src/evaluate.py:35-37`)**: Reported inference time is `decision_function(Xva)` + `decision_function(Xte)` combined.

## 4. Specific Gotchas

1. **`classnum` leakage & V1/V5 feature mismatch**:
   - **V1 saved results**: **CONTAMINATED** — `V1_QNN_NSLKDD/results/final_results.txt:41` shows `q5: classnum` (Kaggle parquet difficulty score) in top-8 features.
   - **V5 saved results**: **NOT contaminated (CLEAN)** — `V5_Classical_SVM_NSLKDD/results/feature_importance.png` and `normalized_features.png` show 8 clean features (`service_rate, dst_bytes, src_bytes, same_srv_rate, flag_rate, diff_srv_rate, dst_host_same_srv_rate, dst_host_srv_count`).
   - **Both codebases have the bug**: `V1_QNN_NSLKDD/src/preprocess.py:50` and `V5_Classical_SVM_NSLKDD/src/preprocess.py:50` both omit `"classnum"` from `DROP_EXTRA`. Fix both together.
2. **V1 original-style blind to `q6, q7`**: Unidirectional CNOT chain + 2 layers + `Z0..Z3` readout puts `q6, q7` outside backward light cone (`influence_pct ~ 1e-6%`).
3. **Val threshold hurts on `KDDTest+`**: Distribution shift makes default `logit >= 0` beat val-tuned threshold on test F1 for 3/4 V1 models (and V5 RBF original).
4. **Dict-order assumptions**: `V1_QNN_NSLKDD/main.py:44-46` saves `next(iter(models.values()))[0]` as `qnn_improved.pt` / `optimized_theta.npy`; `V1_QNN_NSLKDD/src/visualize_data.py:80` and `V5_Classical_SVM_NSLKDD/src/visualize_data.py:76-81` plot `next(iter(runs.values()))` (V5 intentionally labels `"original-settings SVM"` on line 79, plotting the un-tuned `C=1` model).
5. **Missing `data/` dir**: Neither V1 nor V5 tracks `data/.gitkeep`.
