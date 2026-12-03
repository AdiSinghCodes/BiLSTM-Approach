"""CheMeleon D-MPNN Molecular Encoder wrapped for Continual Learning.

Loads the pre-trained CheMeleon BondMessagePassing foundation backbone
(MIT/BASF 2025, trained on 1M PubChem molecules predicting 1,613 Mordred descriptors)
and strips away Chemprop's default Lightning training/loss pipeline so that our
custom Continual Learning logic (Anchor Loss + Decoupled L2-ER) controls training.
"""
from pathlib import Path
from urllib.request import Request, urlopen

import torch
import torch.nn as nn
from chemprop import featurizers, nn as chemprop_nn
from chemprop.data import BatchMolGraph
from rdkit.Chem import MolFromSmiles

CHEMELEON_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt?download=1"


def get_chemeleon_checkpoint(ckpt_path: str | Path | None = None) -> Path:
    """Locate or download the official CheMeleon message-passing weights."""
    candidates = []
    if ckpt_path is not None:
        candidates.append(Path(ckpt_path))
    candidates.append(Path(__file__).resolve().parent / "chemeleon_mp.pt")
    candidates.append(Path.home() / ".chemprop" / "chemeleon_mp.pt")

    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            return p

    ckpt_dir = Path.home() / ".chemprop"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mp_path = ckpt_dir / "chemeleon_mp.pt"
    print(f"[CheMeleon] Downloading foundation weights to {mp_path} ...")
    tmp_path = ckpt_dir / "chemeleon_mp.pt.tmp"
    req = Request(CHEMELEON_URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp_path.replace(mp_path)
    print("[CheMeleon] Download complete.")
    return mp_path


class MolGraphEncoder:
    """Pre-featurizes all SMILES strings into Chemprop MolGraphs once in RAM
    so training batches only collate indices into a BatchMolGraph."""

    def __init__(self, smiles_list):
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.graphs = []
        for s in smiles_list:
            mol = MolFromSmiles(s)
            if mol is None:
                raise ValueError(f"Invalid SMILES encountered during featurization: {s}")
            self.graphs.append(self.featurizer(mol))
        print(f"[MolGraphEncoder] Pre-featurized {len(self.graphs):,} molecules into 2D graphs.")

    def __call__(self, indices, device=None) -> BatchMolGraph:
        selected = [self.graphs[int(i)] for i in indices]
        bmg = BatchMolGraph(selected)
        if device is not None:
            bmg.to(device=device)
        return bmg


class CheMeleonMolecule(nn.Module):
    """CheMeleon BondMessagePassing (2048-dim) -> MeanAggregation -> MLP -> per-task heads.

    Multi-head (task-incremental) architecture:
    - Shared backbone: Pre-trained CheMeleon D-MPNN encoder + projection MLP
    - Separate linear head per task so new tasks never overwrite old heads directly
    - Exposes hidden representations for Anchor Preservation and L2-ER SVD steps
    """

    def __init__(self, n_tasks: int, mlp_dim: int = 256, dropout: float = 0.1,
                 ckpt_path: str | Path | None = None):
        super().__init__()
        mp_path = get_chemeleon_checkpoint(ckpt_path)
        chemeleon_mp = torch.load(mp_path, map_location="cpu", weights_only=True)

        self.message_passing = chemprop_nn.BondMessagePassing(**chemeleon_mp["hyper_parameters"])
        self.message_passing.load_state_dict(chemeleon_mp["state_dict"])
        self.agg = chemprop_nn.MeanAggregation()

        backbone_dim = self.message_passing.output_dim  # 2048 for CheMeleon
        self.mlp = nn.Sequential(
            nn.Linear(backbone_dim, mlp_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(mlp_dim, 1) for _ in range(n_tasks)])
        self.backbone_dim = backbone_dim
        self.mlp_dim = mlp_dim
        self._last = {}

    def features(self, bmg: BatchMolGraph) -> torch.Tensor:
        """Forward pass through CheMeleon D-MPNN + aggregation + dense projection."""
        H_v = self.message_passing(bmg)
        graph_pooled = self.agg(H_v, bmg.batch)
        f = self.mlp(graph_pooled)
        self._last = {"graph": graph_pooled.detach(), "mlp": f.detach()}
        return f

    def forward(self, bmg: BatchMolGraph, task_id: int) -> torch.Tensor:
        return self.heads[task_id](self.features(bmg)).squeeze(-1)

    def hidden_activations(self) -> dict:
        """Return detached hidden activations for Effective Rank monitoring."""
        return {k: v for k, v in self._last.items()}
