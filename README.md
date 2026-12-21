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

**Notebook structure** (same order in all three notebooks; the cell indices below are exact)

| Cells | Content |
|---|---|
| 0 | imports, model definitions, grid and basis construction, reference basis responses |
| 1–2 | `RUN_SEED` (set in cell 0), `TRAIN_SEED`/`TEST_SEED`, `BASIS_SOURCE`, `assert_disjoint`, `train_signatures` |
| 3–5 | linear operator training (DeepONet on the `M` basis pairs) |
| 6–8 | linear evaluation: closed-form superposition of the basis responses |
| 9–10 | nonlinear data and pseudo-label pre-training — this stage alone is the *Loss: linear pseudo-labels* row of Table 6 |
| Picard cell | nonlinear stage: Picard refinement (`epochs2` loop) |
| last 2 | nonlinear evaluation on 100 unseen inputs, error statistics and figures |

