# Muon on matrix quadratics

How much does a Muon update gain or lose by changing the singular values of the gradient? This project studies that question on strongly convex matrix quadratics. An exact line search gives each direction its best step size. One-step efficiency is the fraction of the loss decrease achieved by a full Newton step.

The report derives a sharp worst-case efficiency for the exact polar step at a fixed Hessian and gradient rank. It also separates two sources of lost progress, the alignment of the gradient directions with curvature and the choice of step length along each direction. A rational certificate gives a rank-16 example where five quintic Newton–Schulz iterations fall below the worst-case efficiency of the exact polar step.

[Full report (Russian)](docs/report.md) · [Independent audit (Russian)](docs/audit.md) · [Краткое руководство на русском](README.ru.md)

## Explore the experiments

| Experiment | What to look for | Recorded outputs |
| --- | --- | --- |
| E1 · One-step geometry | Across 144 configurations, the polar step beat gradient descent in 34, gradient descent won in 101, and 9 tied within tolerance. | [Figure](results/figures/E1.png) · [Table](results/tables/E1.csv) |
| E2 · Finite Newton–Schulz | A sweep over two-level singular spectra locates the dip in efficiency. The separate rational certificate verifies a specific point below the polar bound. | [Figure](results/figures/E2.png) · [Table](results/tables/E2.csv) |
| E3 · Optimization trajectories | On the aligned problem, the five-step update makes less progress than polar on its first step but reaches the target loss sooner. Eight methods are compared on three problems. | [Figure](results/figures/E3.png) · [Table](results/tables/E3.csv) |

![E2. One-step efficiency against the smaller singular value. The five-step quintic curve dips below the dotted polar bound.](results/figures/E2.png)

## Reproduce the results

Run the following commands from the repository root. The dependency versions were tested with Python 3.14.4 on Windows. The experiments generate their inputs locally and run on CPU.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe experiments/reproduce.py
```

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/reproduce.py
```

The runner checks the rational inequalities, runs E1–E3, and writes three figures, three CSV tables, and a JSON summary under `runs/latest/`. Use `--output-dir runs/trial-2` to keep another run. The published figures and tables live under [results/](results/), alongside the [original JSON summary](results/results.json) and [original console output](results/run.log).

The E2 minima are over the sampled grid. For E3, compare the stopping flag (`hit`) as well as the step count. A run that uses all 10,000 steps can finish above the target relative loss of $10^{-6}$. Floating-point differences can affect iteration counts. In the Windows rerun, NS(5) took 184 steps on the aligned problem (182 in the report), and optimal spectral Newton took 599 on the randomly rotated problem (556 in the report).

## Repository guide

- [docs/report.md](docs/report.md) contains the model, proofs, literature discussion, and interpretation of E1–E3. The [audit](docs/audit.md) records an independent review. Its separately referenced audit scripts were absent from the supplied archive materials.
- [experiments/reproduce.py](experiments/reproduce.py) implements the experiments and the Bernstein interval certificate with exact rational arithmetic.
- [proofs/MuonProofs.lean](proofs/MuonProofs.lean) contains seven scalar lemmas in Lean 4 with Mathlib. Compilation is unverified. To check them, copy the file into an existing Mathlib project and run `lake env lean MuonProofs.lean` there. The matrix arguments are in the report.
- [results/figures/](results/figures/) and [results/tables/](results/tables/) hold the outputs used in the report. Each filename corresponds to the experiment number in §6.
