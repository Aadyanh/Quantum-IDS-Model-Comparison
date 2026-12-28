# Subsystem Guide: Quantum Simulators & CUDA-Q Verification (V1–V4)

Load when modifying quantum circuits, statevector math, `selftest()`, or CUDA-Q subprocess verification.

## 1. PyTorch Exact Simulator Comparison

| Version | File | Qubits / Dim | Dtype | Encoding | Gates per Layer | Entanglement | Readout |
|---|---|---|---|---|---|---|---|
| V1 | `V1_QNN_NSLKDD/src/quantum_classifier.py` | 8 / 256 | `float32` (real) | `RY(pi*x)` product (`quantum_encoder.py`) | `RY(theta)` (`Ug` 256×256) | `L+1` linear CNOT chains (`finv`) | `<Z_0..Z_7>` + `Linear(8,1)` (`all`) or `mean(Z_0..Z_3)` + `Linear(1,1)` (`mean4`) |
| V2 | `V2_QSVM_UNSW/src/quantum_kernel.py` | 6 / 64 | `float32` (real) | `RY(pi*scale*x)` product | None (feature map only) | **None** (product state) | Primal quadratic `phi^T W_sym phi + b` |
| V3 | `V3_QNN_CICIDS2017/src/quantum_model.py` | 6 / 64 | `complex64` | L2-norm real amplitude (`[0,1]`) | `RZ@RY@RX` (`Ug` 64×64) | `L` linear CNOT chains (`finv`) | `<Z_0>` + `Linear(1,1)` |
| V4 | `V4_HQNN_TONIOT/src/hybrid_model.py` | 16 / 65,536 | `complex64` | `RY(pi*x)` product (`sigmoid` input) | `RZ@RX`, 4-qubit Kron groups (`16×16`) | `L` linear CNOT chains (`finv`) | `<Z_0..Z_15>` + `Linear(16,1)` |

### Shared Conventions
- **Bit ordering**: Qubit 0 is **MSB** across all four versions.
- **CNOT chain permutation (`finv`)**: For linear chain `cx(0,1)..cx(n-2,n-1)`, output basis index is prefix-XOR of bits (`np.cumsum(bits, 1) % 2`); inverse permutation is built via `finv = np.empty(dim, dtype=np.int64); finv[y] = xs` and applied via `R.index_select(1, self.finv)` (V1/V3) or `psi.index_select(1, self.finv)` (V4).
- **Unitary vs statevector**: V1 & V3 build full $2^n\times2^n$ circuit matrix `R` once per step and matmul `(B, 2^n) @ R`. V4 evolves `(B, 65536)` statevector directly via 4-qubit Kronecker groups to stay tractable at 16q.

## 2. Verification Paths

### Dense Reference Self-Tests (V3, V4 — CPU Only)
- `V3_QNN_CICIDS2017/src/quantum_model.py:126-139` (`selftest()`): Compares `QNN` vs NumPy `complex128` `_dense_reference` on `(n=6, L=4)` and `(n=4, L=2)` (`err < 1e-4`).
- `V4_HQNN_TONIOT/src/hybrid_model.py:149-161` (`selftest()`): Compares `QuantumLayer` vs NumPy `complex128` `_dense_reference` on `(n=9, L=2)` and `(n=4, L=1)` (`err < 1e-4`).

### CUDA-Q Subprocess Verification (V1, V2, V4)
Why subprocess: `cudaq` and `torch` have conflicting CUDA/LLVM runtimes in the same process. All three run with `timeout=900` via `subprocess.run([sys.executable, ...])`.

| Version | Trigger & Worker | Artifact Written | Target | Samples | Ref Precision |
|---|---|---|---|---|---|
| V1 | `quantum_classifier.py:cudaq_check` → `src/cudaq_verify.py` | `results/circuit_check.npz` (`x, theta, Z`) | `qpp-cpu` | 64 | Recomputed in `float64` |
| V2 | `quantum_kernel.py:cudaq_check` → `src/cudaq_verify.py` | `results/kernel_check.npz` (`x` [= `scale*Xte`], `K`) | `qpp-cpu` | 100 | Recomputed in `float64` |
| V4 | `cudaq_worker.py:verify_with_cudaq` → writes & runs `results/cudaq_verify_run.py` | `results/cudaq_check.npz` (`x, th, ref`) + `cudaq_check.txt` | `nvidia` → `qpp-cpu` | 8 | Computed in `float32`, cast to `float64` |

### CUDA-Q Verification Gotchas
1. **Truncated `pi`**: `V1_QNN_NSLKDD/src/cudaq_verify.py:17`, `V2_QSVM_UNSW/src/cudaq_verify.py:17`, and `V4_HQNN_TONIOT/src/cudaq_worker.py:33` hardcode `3.14159265359` instead of `math.pi`, adding ~`2e-13` angle error (~`1e-12` state/expectation error).
2. **V4 `float32` floor**: `V4_HQNN_TONIOT/src/cudaq_worker.py:58-65` evaluates `model.q_layer` in `float32` before casting `ref` to `float64`, capping achievable agreement at ~`1e-6`.
3. **Non-fatal failure & orphan files**: With `CUDAQ_CHECK=True` (default in V1/V2/V4) and no `cudaq` installed (`cuda-quantum-cu12` is commented out in `requirements.txt:8`), the `.npz` (and V4's `results/cudaq_verify_run.py` + `results/cudaq_check.txt`) are still written before subprocess fails and falls back to `"not run"` / `"skipped"`.
4. **V4 CPU timeout risk**: On `qpp-cpu` fallback at 16q, `8 × 16 = 128` sequential `cudaq.observe` calls can hit the 900s timeout, which `V4_HQNN_TONIOT/src/cudaq_worker.py:77-78` catches and misreports as `"skipped (...)"`.
5. **Keeping verifiers in sync**: Any gate-order, encoding, or readout edit in V1/V2/V4 requires updating the corresponding `@cudaq.kernel` in `cudaq_verify.py` / `cudaq_worker.py` (and `_dense_reference` in V3/V4).
