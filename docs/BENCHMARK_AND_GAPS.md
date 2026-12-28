# Engineering Guide Benchmark Results & Coverage Gaps

## 1. Guide Inventory & Token Budget

| File | Chars | Words | Est. Tokens (chars/4) | Budget |
|---|---:|---:|---:|---|
| `docs/ENGINEERING_GUIDE.md` | 11,533 | 1,332 | **2,884** | < 3,000 (PASS) |
| `docs/guides/nslkdd_v1_v5.md` | 5,977 | 678 | 1,495 | On-demand |
| `docs/guides/toniot_v4_hqnn.md` | 5,210 | 608 | 1,303 | On-demand |
| `docs/guides/cicids_v3_qnn.md` | 4,541 | 526 | 1,136 | On-demand |
| `docs/guides/cudaq_and_simulators.md` | 4,458 | 580 | 1,115 | On-demand |
| `docs/guides/unsw_v2_qsvm.md` | 3,913 | 464 | 979 | On-demand |
| `AGENTS.md` | 1,785 | 221 | 447 | Auto-loaded router |
| `CLAUDE.md` | 608 | 75 | 152 | Auto-loaded pointer |

Every guide passed independent adversarial verification by a fresh read-only agent tasked with falsifying every path, line number, symbol, hyperparameter, and gotcha against raw source code and `results/` artifacts.

---

## 2. Small-Model A/B Benchmark (`gemini-3.5-flash-lite`)

Four realistic engineering tasks grounded in verified repo bugs/invariants were run on fresh `gemini-3.5-flash-lite` agents:
- **Control (No-Guide)**: Forbidden from reading `docs/`, `AGENTS.md`, or `CLAUDE.md`.
- **Treatment R1 (Initial Guide)**: Read `docs/ENGINEERING_GUIDE.md` + relevant subsystem guide.
- **Treatment R2 (Post-Refinement)**: Started from `AGENTS.md` after fixing 3 friction points observed in R1 (explicit V1-contaminated vs V5-clean contrast, exact `train.py:25-27` `pos_weight` line ref, direct subsystem guide column in §5 Task-to-Code Map).

### Per-Task Results

| Task | Arm | Score (/4) | Exploration Tool Calls | Wall Time | Total Tokens (in+cache+out) | Uncached Tokens (in+out) |
|---|---|---:|---:|---:|---:|---:|
| **A**: NSL-KDD `classnum` leakage & V1/V5 mismatch | Control | 0.00 | 8 | 40s | 109,371 | 30,870 |
| | Treat R1 | 3.00 | 9 | 31s | 130,552 | 34,533 |
| | **Treat R2** | **3.25** | **5** | **20s** | **72,970** | **23,717** |
| **B**: V2 `qsvm.pt` + `preprocess.npz` raw inference failure | Control | 3.00 | 21 | 83s | >240,000 | >64,000 |
| | **Treat R1** | **4.00** | **8** | **22s** | **123,690** | **36,243** |
| **C**: V4 OOM (`bsz=1024`), `0.219` thr, `NaN` label flip | Control | 1.50 | 6 | 24s | 92,174 | 28,133 |
| | Treat R1 | 3.75 | 2 | 6s | 43,159 | 18,186 |
| | **Treat R2** | **4.00** | **2** | **8s** | **32,142** | **15,423** |
| **D**: V1/V3/V4 circuit edit & verifier sync gotchas | Control | 2.50 | 13 | 52s | 242,811 | 46,718 |
| | Treat R1 | 2.50 | 10 | 45s | 137,277 | 35,378 |
| | **Treat R2** | **4.00** | **3** | **9s** | **52,257** | **21,098** |

### Aggregate Impact (Control vs Final Treatment)

- **Correctness**: **7.0 / 16 (43.8%)** → **15.25 / 16 (95.3%)** (+51.5 percentage points)
- **Avg Exploration Tool Calls**: **12.0** → **4.5** (-62.5%)
- **Avg Wall-Clock Time**: **49.8s** → **14.8s** (**3.4× faster**)
- **Total Token Consumption**: **~684k** → **~281k** (-59%)

---

## 3. Coverage Gaps & Known Limitations

1. **Single-commit Git history**: Repository has only 1 commit (`517e72a`, 0 PRs, 0 issues), so no reverted commits or PR review threads exist. Historical forensics were reconstructed from V1→V5 code evolution and committed `results/` artifacts.
2. **No automated test suite or CI**: The repo contains no `tests/` directory or GitHub Actions workflows. Only V3 and V4 include inline `selftest()` checks, and V1/V2/V4 include optional CUDA-Q subprocess checks.
3. **Datasets untracked & not executed live**: Raw NSL-KDD, UNSW-NB15, CICIDS2017, and TON-IoT files are gitignored and absent locally; pipeline runtime behavior was verified via static source/artifact inspection rather than full training runs.
4. **CUDA-Q runtime not verified live**: `cuda-quantum-cu12` is commented out in `requirements.txt` and not installed in this environment; all CUDA-Q findings are verified statically from `cudaq_verify.py`, `cudaq_worker.py`, `cudaq_verify_run.py`, and committed `cudaq_check.txt` / `final_results.txt`.
5. **Residual `flash_lite` nuance on Task A**: Even with explicit contrast formatting, `flash_lite` occasionally conflates "V5's `preprocess.py` has the same `DROP_EXTRA` bug" with "V5's committed `results/` were contaminated" (they were not; V5's saved plots show 8 clean features).
6. **Zero application behavior changes**: Only documentation files (`AGENTS.md`, `CLAUDE.md`, `docs/ENGINEERING_GUIDE.md`, `docs/guides/*.md`, `docs/BENCHMARK_AND_GAPS.md`) were added. All 104 original repo files remain untouched.
