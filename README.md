# Conjugate Generalized Bayesian Inference for Discrete Doubly Intractable Problems

Code to reproduce the experiments in the paper.

## Folders
- `LRM/`: the method (LRM-Bayes)
- `experiments/`: notebooks and scripts that run the experiments
- `data/`: datasets, described in `data/README.md`
- `DiscreteFisherBayes/`: code for the comparison method

## Installation
```bash
conda create -n lrm python=3.13.2
conda activate lrm
pip install -r requirements.txt
```

## Reproducing the figures
For each figure, the table shows the code that reproduces it. Paths are inside `experiments/`.
Figure 1 is a diagram and has no code.

| Figure | Notebook |
|---|---|
| 2 | `counts/univariate/univariate-count-data-CMP-alpha-1` |
| 3 | `counts/univariate/sensitivity-alpha-neighbours-vs-posterior` |
| 4 | `counts/graphical/plotting-all-BRCA` |
| 5 | `counts/autoregressive/criminal-offences-dataset` |
| 6 | `lattices/Ising/ising-model` |
| 7 | `lattices/Potts/bedmap-experiment` |
| 8 | `counts/univariate/non-Gaussian-priors-small-n` |
| 9 | `counts/univariate/univariate-count-data-CMP-vary-q` |
| 10 | `counts/univariate/lrm-increasing-n` |
| 11 | `counts/graphical/sensitivity-alpha` |
| 12 | `counts/graphical/plotting-all-BRCA` |
| 13 | `counts/autoregressive/fit-simulated-INGARCH_1_CMP` |
| 14 | `lattices/Ising/ising-grid-plots` |
| 15 | `lattices/Ising/sensitivity-ising-model` |
| 16 | `lattices/Potts/simulated-potts_model` |
| 17 | `lattices/Potts/sim-small-potts_model-vary-alpha` |
| 18 | `appendix/LRM-robust-posterior-univariate-CMP` |

Some figures use results saved by other code, which should be run first:
- Figure 2: `counts/univariate/benchmark-methods.py` (run once with `theta2 = 1.25` and once with `theta2 = 0.75`, set inside the file) and `counts/univariate/all-methods-comp-time`.
- Figures 4 and 12: in `counts/graphical/`, `BRCA-study-DFD-vs-LRM`, `BRCA-study-LRM-horseshoe-prior-changing-alpha` and `BRCA-study-LRM-spike-n-slab`.
- Figure 5: the reported estimates also use `counts/autoregressive/criminal-offences-dataset-fit-phi`.
- Figure 11: `counts/graphical/BRCA-study-DFD-vs-LRM`.

Slow computations are skipped by default (`RUN = False`) and saved results are loaded instead.
To save a figure to file, uncomment its `savefig` line or set `SAVE = True`.

## Credit
`DiscreteFisherBayes/` is a copy of https://github.com/takuomatsubara/Discrete-Fisher-Bayes,
included with permission. We made minor changes to its imports so it runs from this repository.
