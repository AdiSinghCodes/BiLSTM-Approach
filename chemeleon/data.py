"""Tox21 Scaffold-Split Continual Learning Stream Loader for CheMeleon."""
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

NON_ASSAY = {"smiles", "mol_id", "id", "name", "compound", "cid", "inchikey", "index"}


class Task:
    """One sequential assay task with scaffold-disjoint train/test indices and labels."""

    def __init__(self, tid: int, name: str, train_idx: np.ndarray, train_y: np.ndarray,
                 test_idx: np.ndarray, test_y: np.ndarray):
        self.tid = tid
        self.name = name
        self.train_idx = train_idx
        self.train_y = train_y
        self.test_idx = test_idx
        self.test_y = test_y

    def __repr__(self) -> str:
        return (f"Task({self.tid}, {self.name}, train={len(self.train_idx)} "
                f"[{int(self.train_y.sum())} pos], test={len(self.test_idx)} [{int(self.test_y.sum())} pos])")


def find_tox21_csv(explicit_path: str | None = None) -> str:
    """Locate tox21.csv across standard project directories."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    candidates.extend([
        os.path.join(script_dir, "tox21.csv"),
        os.path.join(root_dir, "Skeleton_Code", "tox21.csv"),
        os.path.join(root_dir, "chemberta-testing", "tox21.csv"),
        os.path.join(root_dir, "tox21.csv"),
        "tox21.csv",
    ])
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Could not find tox21.csv. Checked: {candidates}")


def load_tox21_table(csv_path: str | None = None):
    """Load Tox21 CSV and filter to valid RDKit-parsable SMILES."""
    path = find_tox21_csv(csv_path)
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    smi_col = lower["smiles"]
    assay_cols = [c for c in df.columns if c.lower() not in NON_ASSAY]

    valid_mask = df[smi_col].apply(lambda s: isinstance(s, str) and Chem.MolFromSmiles(s) is not None)
    df = df.loc[valid_mask].reset_index(drop=True)
    return df, smi_col, assay_cols, path


def scaffold_ids(smiles_series) -> np.ndarray:
    """Group molecules by Bemis-Murcko scaffold so no scaffold leaks across train/test."""
    scaf_map = {}
    out = np.empty(len(smiles_series), dtype=int)
    for i, s in enumerate(smiles_series):
        mol = Chem.MolFromSmiles(str(s))
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else str(s)
        if sc not in scaf_map:
            scaf_map[sc] = len(scaf_map)
        out[i] = scaf_map[sc]
    return out


def global_test_mask(scaf: np.ndarray, test_frac: float = 0.2, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    order = rng.permutation(int(scaf.max()) + 1)
    n_test_scaf = int(round(test_frac * len(order)))
    test_scafs = set(order[:n_test_scaf])
    return np.array([s in test_scafs for s in scaf], dtype=bool)


def load_tox21_stream(csv_path: str | None = None, n_tasks: int = 5,
                      test_frac: float = 0.2, min_pos: int = 25, seed: int = 0):
    """Build the 5-task Tox21 continual learning stream."""
    df, smi_col, assay_cols, resolved_path = load_tox21_table(csv_path)
    scaf = scaffold_ids(df[smi_col])
    te_mask = global_test_mask(scaf, test_frac=test_frac, seed=seed)
    smiles = df[smi_col].to_numpy()

    tasks = []
    for col in assay_cols:
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        valid = ~np.isnan(y)
        tr = np.where(valid & ~te_mask)[0]
        te = np.where(valid & te_mask)[0]
        if len(tr) < 100 or len(te) < 50:
            continue
        if min(y[tr].sum(), y[te].sum()) < min_pos or min((1 - y[tr]).sum(), (1 - y[te]).sum()) < min_pos:
            continue
        tasks.append(Task(len(tasks), col, tr, y[tr], te, y[te]))
        if len(tasks) == n_tasks:
            break

    print(f"[Data] Loaded {resolved_path} -> {len(tasks)} scaffold-split tasks:")
    for t in tasks:
        print(f"  {t}")
    return smiles, tasks
