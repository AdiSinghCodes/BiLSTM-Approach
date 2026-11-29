# Continual learning on molecules - skeleton (Aditya: BiLSTM + anchor + L2-ER)

Everything that is plumbing is written and tested. Everything that is **your method** is a stub with a
docstring telling you exactly what goes there and where the trap is. Nothing in here is a finished model and
none of the numbers it prints on synthetic data mean anything.

## Setup (10 minutes)

```
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux/Mac
pip install -r requirements.txt
python check_setup.py             # must end with ALL CHECKS PASSED
```

## What is where

| file | what it is | who writes it |
|---|---|---|
| `common/data.py` | molecule table -> scaffold groups -> task stream | done |
| `common/smiles.py` | chemistry-aware SMILES tokenizer and vocabulary | done |
| `common/metrics.py` | AUC, AUPRC, ACC / AAA / BWT / FM, bootstrap CI | done |
| `common/engine.py` | sequential loop, evaluation matrix, the hooks your method plugs into | done |
| `aditya/model.py` | the network | done, adjust freely |
| `aditya/method.py` | **your continual-learning method** | **you** |
| `aditya/run.py` | one command = one configuration, writes `results/<name>/summary.json` | done |

## The two rules that keep your results publishable

1. **Fill the whole evaluation matrix.** After every task the model is tested on every task seen so far,
   not just the newest. ACC, AAA, BWT and FM all come from that matrix; a run that only reports final
   accuracy cannot produce them and cannot be compared with anything.
2. **Change one thing at a time.** Same data, same seed, same number of updates between two runs you intend
   to compare. Three seeds minimum before you believe a difference, and report the bootstrap CI
   (`common.metrics.bootstrap_ci`), not a bare mean.

## Before you report any number

- Run the plain baseline **and** the fresh-model reference (`--fresh`). Without the fresh reference you
  cannot tell "the method helps" from "the task got easier".
- Check the per-task positive counts the loader prints. AUPRC computed on 5 positives is noise.
- Keep `results/` - every run writes its full config into `summary.json`, which is what you will need when
  someone asks in a meeting what settings produced a number.
