# Supplementary code — Picard-Informed Basis Operators (PIBOs)

This archive contains the source code used to produce the experimental results in the
paper *Picard-Informed Basis Operators for Generalizable Few-Shot PDE Learning*.
It covers the three benchmarks reported in the main text — 2D Poisson,
reaction–diffusion (RD) and (steady) Navier–Stokes / Stokes — together with the
baseline implementations used for comparison.

---

## 1. Environment

- Python 3.9
- PyTorch with CUDA (the reported runs used a single NVIDIA RTX 3080 Ti, 12 GB)
- Install with:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists the core scientific stack with pinned versions, plus the
extra packages needed by the baselines (`einops`, `PyYAML`, `h5py`) and by the
NGSolve-based Navier–Stokes data generator (`ngsolve`). If your CUDA driver requires
a different PyTorch build, install that wheel first and keep the remaining pins.

> **Note on `scipy`.** The code uses `scipy.integrate.simpson`, which exists in
> SciPy ≥ 1.6. The legacy alias `simps` was removed in SciPy 1.14, so do not relax
> the pin to a newer major release without re-running the notebooks.

---

## 2. Layout

```
FBNOs_Code/
├── FBNO_possion_2d.ipynb      # 2D Poisson benchmark (proposed method)
├── FBNO_RD.ipynb              # reaction–diffusion benchmark
├── FBNO_NS.ipynb              # steady Navier–Stokes / Stokes benchmark
├── generate_data/             # data generators used by the notebooks
│   ├── generate_data_2d.py    # Gaussian random fields + FD Poisson solver
│   ├── generate_data_RD.py    # RD solver (time stepping)
│   ├── generate_f_2d.py
│   └── generate_NS_newton.py  # NGSolve finite-element NS/Stokes solver
└── baselines/                 # baseline implementations
    ├── DeepONet.ipynb, FNO.ipynb, PI_DeepONet.ipynb
    ├── PINO.py, Transolver.py, NIPS.py, mamba.py
    ├── train_utils/, models/
    └── utilities.py, random_fields.py, normalizer.py, testloss.py
```

---

## 3. Data generation and the train/test split

All inputs are Gaussian random fields with spectral exponent `alpha` (`beta` in the
paper): `E|f_k|^2 ∝ (1+|k|^2)^{-alpha}`. Reference solutions are computed with the
solvers in `generate_data/` — a second-order five-point finite-difference Laplacian for
Poisson, a finite-difference time-stepping solver for RD, and an NGSolve finite-element
solver for Navier–Stokes.

`generate(..., seed=s)` draws the samples sequentially from `s` and then restores the
global NumPy state, so two calls with the **same** seed return the *same* fields without
the call leaking a reseed into the rest of the notebook. Training and evaluation
therefore use separate seed streams:

| | training | evaluation |
|---|---|---|
| Poisson | `TRAIN_SEED = 1234` | `TEST_SEED = 90001` |
| Reaction–diffusion | `TRAIN_SEED = 42` | `TEST_SEED = 90001` |
| Navier–Stokes | `TRAIN_SEED = 1234`, `TRAIN_SEED2 = 4321` | `TEST_SEED = 90001`, `TEST_SEED2 = 90002` |

Each notebook calls `assert_disjoint(...)` right after generating the evaluation set.
It raises if any evaluation input is element-wise identical to a training input and
prints a one-line summary otherwise. The training signatures are computed once, where
the full-resolution array is still in memory (`train_signatures`), so the check costs a
few kB instead of a copy of the whole training set:

```
[poisson/nonlinear] evaluation set is disjoint from the training set: 100 evaluation samples vs 1000 training samples
```

Reproducibility runs: `RUN_SEED` (default 42) seeds NumPy, `random` and PyTorch.
The reported numbers are averages over five seeds; set `RUN_SEED = 0,1,2,3,4` and
average the printed test errors to reproduce them.

---

## 4. Running the proposed method

1. `cd FBNOs_Code`
2. Start Jupyter with the data generators on the import path:

   ```bash
   PYTHONPATH=generate_data jupyter notebook
   ```

3. Open the notebook for the benchmark you want and run the cells in order.

Each notebook is self-contained: the data are generated inside the notebook through
the helper modules, so no external dataset or pre-computed file is required. Each
notebook trains the model and prints the mean and standard deviation of the relative
`L^2` error over the unseen test inputs.

**Notebook structure** (same order in all three notebooks; the indices in Section 5 are exact)

| Cells | Content |
|---|---|
| 0 | imports, model definitions, grid and basis construction, reference basis responses |
| 1–2 | `RUN_SEED` (set in cell 0), `TRAIN_SEED`/`TEST_SEED`, `BASIS_SOURCE`, `assert_disjoint`, `train_signatures` |
| 3–5 | linear operator training (DeepONet on the `M` basis pairs) |
| 6–8 | linear evaluation: closed-form superposition of the basis responses |
| 9–10 | nonlinear data and pseudo-label pre-training — this stage alone is the *Loss: linear pseudo-labels* row of Table 6 |
| Picard cell | nonlinear stage: Picard refinement (`epochs2` loop) |
| last 2 | nonlinear evaluation on 100 unseen inputs, error statistics and figures |

---

## 5. Mapping from paper tables to code

`M` denotes the number of basis functions, which is also the number of supervised
basis pairs.

| Paper | What it reports | Where to run | What to change |
|---|---|---|---|
| Table 1, `tab:linear` | linear Poisson / RD / Stokes, 20 / 50 / 1,000-sample columns | `FBNO_possion_2d.ipynb` cells 0–8, `FBNO_RD.ipynb` cells 0–6, `FBNO_NS.ipynb` cells 0–5 | PIBOs uses `M` samples (`M` = 121 / 49 / 98). For the 20- and 50-sample columns, uncomment `f_train0 = f_train0[:10]` in cell 0 and set the truncation to 20 or 50 (for NS, truncate `f1_train0`/`f2_train0` before the block-diagonal construction). |
| Table 3, `tab:nonlinear` | nonlinear Poisson / RD / NS, 50 supervised + 1,000 unsupervised | `FBNO_possion_2d.ipynb` cells 9–15, `FBNO_RD.ipynb` cells 7–14, `FBNO_NS.ipynb` cells 6–13 | `n_train2` / `N=1000`, `alpha=3.5`, `TRAIN_SEED` |
| Table 6, `tab:components`, row *Loss: linear pseudo-labels* | nonlinear training with pseudo-labels only, no unsupervised samples | pseudo-label pre-training: `FBNO_possion_2d.ipynb` cell 11, `FBNO_RD.ipynb` cell 11, `FBNO_NS.ipynb` cell 9 | stop after that cell, i.e. skip the Picard cell (`epochs2`) |
| Table 6, rows *Loss / Initialization* | ablations of the Picard loss and of the initialization | same notebooks | swap the loss or the initialization in the Picard cell (`epochs2`) |
| Table 5, `tab:basis` | basis-type ablation (hat / Fourier / Chebyshev) | `FBNO_possion_2d.ipynb` cell 0 | replace `generate_basis_functions` with the corresponding basis and re-solve the basis problems |
| Table 2 / Table 4, Appendix tables | OOD mean-shift, B2B comparison, full nonlinear sweep | same notebooks | set `alpha` to the target spectral exponent and add the `delta` shift to the test inputs; no separate script is shipped for these runs |

The distributions, the metric and the basis construction are the ones in
Appendix B of the paper; the table above only maps them onto notebook cells.

---

## 6. Configuration actually used

| Setting | Poisson | Reaction–diffusion | Navier–Stokes |
|---|---|---|---|
| Spatial grid | 101 × 101 | 101 (x) × 1001 (t) | 101 × 101 |
| Fourier truncation `Nt` | 5 | 3 | 3 |
| Basis responses `M` | 121 | 49 | 98 (2 × 49) |
| Fourier modes `Mx = My` | 5 | 5 | 16 |
| Optimizer | Adam, lr 1e-3, wd 1e-4 | Adam, lr 1e-3, wd 1e-4 | Adam, lr 1e-3, wd 1e-4 |
| LR schedule | `StepLR(400, 0.5)` | `StepLR(400, 0.5)` | `StepLR(200, 0.5)` |
| Batch size | 5 | 5 | 5 |
| Linear epochs | 2,500 | 2,500 | 25,000 |
| Nonlinear epochs | 2,000 + 2,000 | 3,000 + 2,000 | 2,000 + 2,000 |
| Nonlinear `StepLR` | (300, 0.5) | (300, 0.5) | (300, 0.5) |
| Solution scaling `scale_c` | 1e4 | 1e4 (applied to the loss only) | u, v: 1e3; p: 1e2 |
| Force interpolation | — | — | P1 nodal interpolation of the 101 × 101 samples (see 8.4) |
| Reaction / viscosity | — | `nu1 = 0.01`, `nu2 = 0.1` | — |
| Nonlinear training inputs | 1,000, `alpha = 3.5` | 1,000, `alpha = 3.5` | 1,000, `alpha = 3.5` |
| Evaluation inputs | 100, `alpha = 3.5` | 100, `alpha = 3.5` | 100, `alpha = 3.5` |

For the Navier–Stokes benchmark the domain is discretised with NGSolve; the branch
input is the pair of forcing components `(f1, f2)`, and the block-diagonal basis
construction yields `2 × (2Nt+1)^2 = 98` basis responses.

---

## 7. Baselines

| Baseline | Entry point | Notes |
|---|---|---|
| DeepONet | `baselines/DeepONet.ipynb` | notebook interface |
| FNO | `baselines/FNO.ipynb` | notebook interface |
| PI-DeepONet | `baselines/PI_DeepONet.ipynb` | notebook interface |
| PINO | `baselines/PINO.py` | `python PINO.py --config <yaml>`; needs `PyYAML` |
| Transolver | `baselines/Transolver.py` | `python Transolver.py`; see the note below |
| NIPS | `baselines/NIPS.py` | command-line training script |
| DeepOMamba | `baselines/mamba.py` | see the note below |

`baselines/*.py` log to Weights & Biases only when `--log` is set; the flag is off by
default, so no account or network access is needed.

**Provenance.** `baselines/train_utils/` and `baselines/models/` follow the public
physics-informed neural-operator code base, including the Fourier-layer backbones;
`baselines/mamba.py` adapts the public DeepOMamba implementation;
`baselines/adam.py` and `baselines/negadam.py` implement the Adam/AdamW variants
referenced in the corresponding papers. Please consult the original releases for their
licensing terms.

### 7.1 Input distribution and train/test split of the baselines

Every baseline must see the *same task* as the proposed method, otherwise the rows of Table 1 are
not comparable. The three baselines that generate their own data now expose that protocol as three
explicit constants at the top of their configuration block:

| Constant | Value | Meaning |
|---|---|---|
| `ALPHA` | `3.5` | spectral exponent of the training fields (the paper's `beta`) |
| `TEST_ALPHA` | `3.5` | spectral exponent of the evaluation fields |
| `TRAIN_SEED` | `1234` | seed of the training stream |
| `TEST_SEED` | `90001` | seed of the evaluation stream; asserted to differ from `TRAIN_SEED` |
| `TEST_SHIFT` | `0.0` | constant mean shift added to the evaluation inputs; `0.4` (DeepONet) / `0.1` (NIPS) reproduces the mean-shift (out-of-distribution) experiment |

An earlier version of these notebooks used `alpha = 4.0` for training and, for FNO, `alpha = 2.0`
for evaluation, with `seed = 1234` on both sides (DeepONet and NIPS additionally added a constant
`+0.4` / `+0.1`). Because the evaluation inputs then came from the training stream, those runs
scored the baselines on shifted copies of their own training inputs, at a spectral exponent
different from the one in the paper's Table 1 caption. The historical values are given in the
comments of each constant so that the earlier numbers remain reproducible.

Two caveats that the code does **not** remove, and that should not be glossed over:

- **Resolution.** The FNO baseline works on a `21 x 21` grid throughout, so its inputs are random
  fields generated *directly* on that grid (wavenumber `|k| <= 10`); the proposed method feeds its
  branch net a `21 x 21` *subsample* of a `101 x 101` field (`|k| <= 50`). The two input
  distributions therefore still differ in bandwidth. Generating the baseline data at full
  resolution and subsampling it would remove the difference but also changes the baseline's
  discretisation, so this is left as a documented caveat rather than silently changed.
- **`PI_DeepONet.ipynb`** implements the anti-derivative form of a *one-dimensional*
  advection–diffusion–reaction problem (`solve_ADR`, output `s = \int u dx`), which is the standard
  PI-DeepONet demonstration and is **not** a 2-D Poisson / RD / Navier–Stokes baseline. It is
  shipped as a reference implementation only and cannot reproduce any row of the 2-D tables.

---

## 8. Code notes

### 8.1 `BASIS_SOURCE`

Both the linear evaluation and the nonlinear stage need a set of basis responses — the
solutions of the PDE for the `M` basis forcings. The notebooks expose this as

```python
BASIS_SOURCE = "learned"   # or "exact"
```

- `"learned"` — the responses predicted by the pretrained linear DeepONet. This is the
  setting described in the paper: the nonlinear stage reuses the *learned* linear
  operator and never queries the solver.
- `"exact"` — the responses returned by the finite-difference / finite-element solver.
  This is the no-learning control: it answers the question "what if the same computed
  basis responses were stored and combined directly, without learning them?".

The Poisson notebook prints both linear errors side by side, so the control can be read
off the same cell.

### 8.2 Solution scaling

The solutions of the three PDEs have small magnitudes, so the values are scaled during
training and rescaled at evaluation. The scaling conventions differ slightly between
the benchmarks (`scale_c = 1e4` for Poisson and RD, `1e3 / 1e2` for the NS velocity and
pressure), and in RD the loss is multiplied by `scale_c` while the labels are kept in
physical units. The multipliers are annotated at the point of use. Since the optimizer
is Adam, which is approximately invariant to a constant rescaling of the loss, these
factors affect the effective step size rather than the minimiser.

### 8.3 Figures written to disk

The RD and NS notebooks write diagnostic figures (`model2_extreme_cases.png` and
similar) to the working directory.

Notebook cell outputs have been cleared; the notebooks are distributed as source.

### 8.4 Force interpolation in the Navier-Stokes generator

The forcing is a datum sampled on a `101 x 101` grid (the notebooks call `generate(..., Nt=dim, Nx=dim)`
with `dim = 101`; the `41 x 41` figure in earlier versions of this note referred to the smoke test at the
bottom of the module). In `generate_data/generate_NS_newton.py`
it is represented in a **P1** space (`FORCE_ORDER = 1`), where the vertex assignment used by
`_force_grid_function` is the complete nodal interpolant. An order-3 space has 10 dofs per
component, so the same vertex loop would leave 18 of the 20 dofs at zero and the force would
collapse to zero at 1/3 and 2/3 of every mesh edge. The velocity/pressure space is unchanged
(`VectorH1` order 3 / `H1` order 2), so the accuracy of the reference solution is unaffected.

---

## 9. Changes relative to the earlier version of this archive

Items **1–3 are correctness fixes to the implementation**, not cosmetic changes: they change
the computed results. The numbers in the current draft were produced with the earlier code, so
the affected rows have to be regenerated with this archive before they are quoted again.

| # | Change | Why | Effect on results |
|---|---|---|---|
| 1 | Poisson: added the Picard refinement stage (`epochs2`) after the pseudo-label pre-training | the earlier notebook stopped after fitting the linear pseudo-labels, so it reproduced the *Loss: linear pseudo-labels* row of Table 6 (1.53e-2) but could not reach the full model | **changes** (Poisson nonlinear) |
| 2 | RD: the Picard loop queries the trunk on the `newdim x newdim` grid (`gridf_c`, 441 rows) instead of the full `1001 x 101` grid (`gridf`, 101101 rows) | a trunk output of `5 x 101101` values cannot be reshaped to `(5, 21, 21)`: the cell raised `RuntimeError` (and asked for ~2.6 GB of activations before that) | **changes** (RD nonlinear); the cell previously did not run |
| 3 | NS: the force is interpolated onto all dofs (P1) instead of the vertex dofs only | see 8.4 — the forcing of the reference problem was defective at the edges and in the element interiors | **changes** (NS) |
| 4 | `generate()` restores the caller's global NumPy state instead of leaving it reseeded | every call silently reset the global RNG stream; this is also why the evaluation inputs used to coincide with the training inputs | none (identical draws) |
| 5 | `assert_disjoint` uses a 64-bit hash and precomputed training signatures | the previous version built an ~800 MB set of raw byte strings for RD and kept an extra full-resolution copy of the training set | none |
| 6 | Newton / Picard solvers apply the step before the convergence test and report the residual of the returned iterate | the loops broke out one step early and printed a stale residual | none on converged solutions |
| 7 | `solve_poisson_2d` slices the second axis with `ny` (was `nx`) | only correct for square grids | none (all grids are square) |
| 8 | RD time stepping vectorised, Dirichlet Laplacian cached | the original inner loop was `1e8` pure-Python iterations, 1–3 h per run | none (same arithmetic, bit-identical output) |
| 9 | NS/RD Picard loops: the unused full-shape `Cm`/`Bm` buffers were dropped, and the coefficient buffer `Em` is now allocated once per step with shape `(batch, M)` instead of the full `(batch, M, dim*dim, 3)` tensor | the old buffers allocated and zero-filled up to 60 MB at every step | none |
| 10 | `train_mse /= len(train_loader2)` where the loop iterates over `train_loader2` | the printed loss was 20x too large (log only) | none |
| 11 | `scipy.interpolate.interp2d` replaced by `RegularGridInterpolator`; the unused `simps = scipy.integrate.simps` alias removed | both were removed in SciPy 1.14 | none |
| 12 | module-level work in `generate_data/*.py` moved under `if __name__ == "__main__":`, unused helpers removed | importing a generator used to run the solver and build a 121 x 121 Cholesky factorisation | none |

`BranchNetCNN2D` is kept: it is an alternative branch network that is not instantiated by the
reported configuration, but it documents the architecture variant. The two RD evaluation cells
(one before the Picard refinement, one after) are now labelled in their printed output, because
they are otherwise identical.

---

## 10. Changes in the second revision of this archive

Items 1–4 change printed numbers and require the corresponding row to be regenerated.

| # | Change | Why | Effect on results |
|---|---|---|---|
| 1 | RD: the 100-sample evaluation of the linear stage used `alpha = 4` while its own training data and the two nonlinear evaluation cells used `alpha = 3.5` | the linear-stage row was measured on an input distribution that appears nowhere else in the notebook (and contradicts the `beta_test = 3.5` in the Table 1 caption) | **changes** (RD linear) |
| 2 | Baselines: `ALPHA` / `TEST_ALPHA` / `TRAIN_SEED` / `TEST_SEED` / `TEST_SHIFT` are now explicit and default to the proposed method's protocol (see 7.1) | DeepONet and NIPS evaluated on `seed = 1234`, i.e. the training stream plus a constant shift; FNO trained at `alpha = 4` and evaluated at `alpha = 2` | **changes** (all baseline rows) |
| 3 | `_field_sig` uses a `blake2b` digest instead of the built-in `hash()` | `hash()` of `bytes` is randomised per process, so a stored signature set could never be reused and the check silently depended on `PYTHONHASHSEED`, which cannot be set from inside the notebook | none |
| 4 | `generate_NS_newton`: `_TOTAL_SOLVES` counter plus `convergence_report()`; `_solve` prints a summary after every batch | `_UNCONVERGED` was filled but never inspected, so a batch in which the Newton iteration did not converge still produced a "reference" solution with no visible signal | none on converged data |
| 5 | Linear-stage diagnostics are now printed as *in-sample* errors | `pred = model(f_train, loc_train)` and the pseudo-label fit were both evaluated on the training inputs, but the output said "Relative L2 Error" / "Test Relative L2 Error" | wording only |
| 6 | Stale shape comments in the RD notebook (`49 x 50 x 50`, `49 x 101 x 41`, `f_test.squeeze(0) # (101, 101)`) and the NS generator docstring (`41 x 41`) corrected | the branch input is `21 x 21` and the RD field is `1001 x 101` | none |
| 7 | `PYTHONHASHSEED` assignment replaced by a comment | assigning `os.environ[...]` after the interpreter has started has no effect and only suggested reproducibility that was not there | none |
