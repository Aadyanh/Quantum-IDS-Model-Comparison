# AGENTS.md

## Start Here

Before exploring files, read [`docs/ENGINEERING_GUIDE.md`](docs/ENGINEERING_GUIDE.md) (~2,900 tokens). It covers architecture, end-to-end workflows, conventions, verified gotchas, and a task-to-code map across all five pipelines (`V1`–`V5`).

## On-Demand Subsystem Guides

Load **only** the guide relevant to your task:

- **NSL-KDD (V1 QNN & V5 Classical SVM)**: `docs/guides/nslkdd_v1_v5.md`
- **UNSW-NB15 (V2 Primal QSVM)**: `docs/guides/unsw_v2_qsvm.md`
- **CICIDS2017 (V3 Amplitude QNN)**: `docs/guides/cicids_v3_qnn.md`
- **TON-IoT (V4 16q Hybrid QNN)**: `docs/guides/toniot_v4_hqnn.md`
- **Quantum simulators, `selftest()`, & CUDA-Q verification**: `docs/guides/cudaq_and_simulators.md`

## Non-Negotiable Repo Rules

1. **No cross-version imports**: `V1`–`V5` are standalone directories; each `main.py` prepends its own root to `sys.path`.
2. **Mirror NSL-KDD preprocessing fixes**: `V1_QNN_NSLKDD/src/preprocess.py` and `V5_Classical_SVM_NSLKDD/src/preprocess.py` are byte-identical—keep them in sync.
3. **Sync circuit verifiers**: Any gate/entanglement/encoding change in `V1`, `V3`, or `V4` must update its paired `_dense_reference`/`selftest()` and/or `@cudaq.kernel` verifier (see `docs/guides/cudaq_and_simulators.md`).
4. **Do not trust README prose over code**: Known README inaccuracies are documented in `docs/ENGINEERING_GUIDE.md` §4.

## Keeping Guides Accurate

Update `docs/ENGINEERING_GUIDE.md` and the affected `docs/guides/*.md` in the same PR whenever you change:
- `src/config.py:CFG` defaults or dataset discovery/cleaning rules
- Quantum circuit ansatz, readout, or verifier kernels
- Saved artifact schemas (`*.pt`, `*.pth`, `*.npz`, `results.json`, `final_results.txt`)
- Any gotcha listed in §4 (remove once fixed)
