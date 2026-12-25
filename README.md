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

## Credit
`DiscreteFisherBayes/` is a copy of https://github.com/takuomatsubara/Discrete-Fisher-Bayes,
included with permission. We made minor changes to its imports so it runs from this repository.
