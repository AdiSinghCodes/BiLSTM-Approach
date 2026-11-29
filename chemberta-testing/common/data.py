"""Molecule table -> scaffold groups -> a stream of continual-learning tasks.

Two data sources:
  * 'synthetic' : generated SMILES + learnable fake assays. No download, runs on a laptop CPU in seconds.
                  Use it while you are writing code. Numbers from it mean nothing.
  * a CSV path  : any MoleculeNet-style file with a 'smiles' column and one column per assay
                  (HIV, Tox21, BACE ... downloaded from the MoleculeNet / DeepChem page).

The stream is built scaffold-wise: molecules sharing a Bemis-Murcko scaffold never land in two different
places. A molecule held out for testing is held out everywhere, so a molecule is never trained on in task 1
and used as a test molecule in task 3.
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

NON_ASSAY = {"smiles", "mol_id", "id", "name", "compound", "cid", "inchikey", "index"}

FRAGS = ["C", "CC", "CCC", "C(C)C", "c1ccccc1", "C(=O)", "O", "N", "Cl", "F", "C#N", "C1CC1",
         "C1CCCCC1", "S", "c1ccncc1", "C=C", "C(=O)O", "C(F)(F)F", "N(C)C", "OC"]


class Task:
    """One task in the stream: its own train and test molecules, and its own label column."""

    def __init__(self, tid, name, train_idx, train_y, test_idx, test_y):
        self.tid = tid
        self.name = name
        self.train_idx = train_idx
        self.train_y = train_y
        self.test_idx = test_idx
        self.test_y = test_y

    def __repr__(self):
        return (f"Task({self.tid}, {self.name}, train={len(self.train_idx)} "
                f"[{int(self.train_y.sum())} pos], test={len(self.test_idx)} [{int(self.test_y.sum())} pos])")


# --------------------------------------------------------------------------- tables
def synthetic_table(n_mols=900, n_tasks=6, seed=0):
    """Random valid molecules with synthetic labels that genuinely depend on structure."""
    from rdkit.Chem import Descriptors
    rng = np.random.RandomState(seed)
    smis, tries = set(), 0
    while len(smis) < n_mols and tries < n_mols * 60:
        s = "".join(rng.choice(FRAGS, rng.randint(2, 6)))
        m = Chem.MolFromSmiles(s)
        if m is not None:
            smis.add(Chem.MolToSmiles(m))
        tries += 1
    smis = sorted(smis)
    feats = []
    carbonyl = Chem.MolFromSmarts("C=O")
    for s in smis:
        m = Chem.MolFromSmiles(s)
        sym = [a.GetSymbol() for a in m.GetAtoms()]
        ri = m.GetRingInfo()
        feats.append([sym.count("C"), sym.count("N"), sym.count("O"), sym.count("S"),
                      sum(x in ("F", "Cl", "Br") for x in sym),
                      ri.NumRings(), int(m.HasSubstructMatch(carbonyl)),
                      Descriptors.MolWt(m) / 100.0, m.GetNumHeavyAtoms() / 10.0])
    F = np.asarray(feats, float)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    cols = {"smiles": smis}
    for t in range(n_tasks):
        pick = rng.choice(F.shape[1], rng.randint(2, 4), replace=False)
        score = F[:, pick] @ rng.randn(len(pick)) + 0.5 * rng.randn(len(smis))
        y = (score > np.quantile(score, rng.uniform(0.45, 0.6))).astype(float)
        y[rng.rand(len(smis)) < 0.1] = np.nan      # missing labels, like a real assay table
        cols[f"SYN{t}"] = y
    return pd.DataFrame(cols), "smiles", [f"SYN{t}" for t in range(n_tasks)]


def load_table(source, csv=None, max_mols=None, seed=0, syn_mols=900, syn_tasks=6):
    if source == "synthetic":
        return synthetic_table(syn_mols, syn_tasks, seed)
    df = pd.read_csv(csv or source)
    smi_col = next(c for c in df.columns if c.lower() == "smiles")
    assay_cols = [c for c in df.columns if c.lower() not in NON_ASSAY]
    if max_mols and len(df) > max_mols:
        df = df.sample(n=max_mols, random_state=seed).reset_index(drop=True)
    return df, smi_col, assay_cols


# --------------------------------------------------------------------------- scaffolds
def scaffold_ids(smiles):
    """Bemis-Murcko scaffold of every molecule, as an integer id. -1 = RDKit could not parse the SMILES."""
    seen, out = {}, []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(-1)
            continue
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception:
            sc = ""
        out.append(seen.setdefault(sc, len(seen)))
    return np.asarray(out, int)


def global_test_mask(scaf, test_frac=0.2, seed=0):
    """One molecule-level test pool shared by every task, split by scaffold (big scaffolds go to train)."""
    groups = {}
    for i, s in enumerate(scaf):
        groups.setdefault(int(s), []).append(i)
    order = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n_train = len(scaf) - int(round(len(scaf) * test_frac))
    mask, filled = np.zeros(len(scaf), bool), 0
    for g in order:
        if filled + len(g) <= n_train:
            filled += len(g)
        else:
            mask[g] = True
    return mask


# --------------------------------------------------------------------------- streams
def stream_by_assay(df, smi_col, assay_cols, scaf, n_tasks=5, test_frac=0.2, min_pos=25, seed=0):
    """One assay = one task (Aditya's setting, and the usual MoleculeNet multi-task setting).

    Tasks whose test split has fewer than `min_pos` positives are skipped: AUPRC on 3 positives is noise.
    """
    te_mask = global_test_mask(scaf, test_frac, seed)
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
    return smiles, tasks


def stream_by_scaffold_group(df, smi_col, assay_col, scaf, n_tasks=5, test_frac=0.2, min_pos=25, seed=0):
    """One group of scaffolds = one task, all tasks predicting the SAME property (Dishita's setting).

    Scaffolds are sorted by size and dealt into `n_tasks` groups, so each task sees chemically different
    cores while the label meaning never changes.
    """
    y = pd.to_numeric(df[assay_col], errors="coerce").to_numpy(float)
    valid = ~np.isnan(y)
    groups = {}
    for i in np.where(valid)[0]:
        groups.setdefault(int(scaf[i]), []).append(i)
    order = sorted(groups.values(), key=lambda g: -len(g))
    buckets = [[] for _ in range(n_tasks)]
    for k, g in enumerate(order):                       # deal round-robin: comparable sizes, disjoint scaffolds
        buckets[k % n_tasks].extend(g)
    rng = np.random.RandomState(seed)
    smiles = df[smi_col].to_numpy()
    tasks, dropped = [], []
    for t, idx in enumerate(buckets):
        idx = np.asarray(sorted(idx))
        sub_scaf = scaf[idx]
        te_local = global_test_mask(sub_scaf, test_frac, seed + t)
        tr, te = idx[~te_local], idx[te_local]
        if min(y[tr].sum(), y[te].sum()) < min_pos:
            dropped.append((t, int(y[te].sum())))
            continue
        tasks.append(Task(len(tasks), f"{assay_col}_g{t}", tr, y[tr], te, y[te]))
    if dropped:
        print(f"[data] dropped scaffold groups with < {min_pos} positives in test: {dropped}")
    return smiles, tasks


def describe(tasks):
    print(f"[data] {len(tasks)} tasks")
    for t in tasks:
        print("  ", t)
