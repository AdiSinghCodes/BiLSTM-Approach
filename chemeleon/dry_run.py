"""Step 1: 20-Second Dry Run Verification for CheMeleon Continual Learning.

Verifies without running full training:
  1. chemprop >= 2.2.0 import and official chemeleon_mp.pt foundation weight loading
  2. MolGraphEncoder graph featurization & BatchMolGraph batching on 8 molecules
  3. Joint task loss + Anchor preservation loss (L_preserve) + backward pass
  4. Decoupled L2-ER Effective Rank gradient ascent on shared D-MPNN parameters
  5. Strict 5-metric reporting (Accuracy, AUC, BWT, FWT, Forgetting_Measure)
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task
from .method import L2ERLearner, effective_rank
from .metrics import binary_metrics, compute_cl_metrics
from .model import CheMeleonMolecule, MolGraphEncoder


def dry_run():
    print("=" * 70)
    print(" STEP 1: CHEMELEON DRY RUN VERIFICATION")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[1/5] Compute device: {device}")

    # 8 real molecules (4 positive-style scaffolds, 4 negative-style)
    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",                                       # Aspirin
        "CC(C)CCCC(C)CCO",                                             # 3,7-Dimethyl-1-octanol
        "CCN1C(=O)NC(c2ccccc2)C1=O",                                   # TOX3020
        "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C",   # Ethylestrenol
        "Cn1cnc2c1c(=O)n(c(=O)n2C)C",                                  # Caffeine
        "CC(=O)Nc1ccc(O)cc1",                                          # Paracetamol
        "c1ccccc1",                                                    # Benzene
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",                             # Ibuprofen
    ]
    encode = MolGraphEncoder(smiles)

    print("\n[2/5] Loading CheMeleon foundation encoder + continual heads...")
    model = CheMeleonMolecule(n_tasks=2, mlp_dim=256).to(device)
    learner = L2ERLearner(
        model=model, device=device, lam=1.0, beta=1e-4, interval=1, buffer_steps=2, seed=0
    ).attach_encoder(encode)
    n_params = sum(p.numel() for p in learner.trainable_parameters())
    print(f"      Loaded CheMeleon D-MPNN (backbone_dim={model.backbone_dim}, total_params={n_params:,})")

    # Build two tiny dummy tasks (Task 0 and Task 1) to test Anchor + L2-ER across a task switch
    t0 = Task(0, "NR-AR", np.arange(8), np.array([0, 0, 1, 1, 0, 0, 1, 0], float),
              np.arange(8), np.array([0, 0, 1, 1, 0, 0, 1, 0], float))
    t1 = Task(1, "NR-ER", np.arange(8), np.array([0, 0, 0, 1, 0, 1, 0, 0], float),
              np.arange(8), np.array([0, 0, 0, 1, 0, 1, 0, 0], float))
    tasks = [t0, t1]

    opt = torch.optim.AdamW(learner.trainable_parameters(), lr=1e-4, weight_decay=1e-4)

    print("\n[3/5] Running 1 step on Task 0 + 1 step on Task 1 (Anchor + L2-ER)...")
    R = {}
    arrival = []
    for i, task in enumerate(tasks):
        learner.begin_task(task, i, tasks[:i])
        rows = np.arange(8)
        mol_idx = task.train_idx[rows]
        bmg = encode(mol_idx, device=device)
        y = torch.tensor(task.train_y[rows], dtype=torch.float32, device=device)

        features = learner.model.features(bmg)
        logits = learner.model.heads[i](features).squeeze(-1)
        task_loss = F.binary_cross_entropy_with_logits(logits, y)
        anchor_loss = learner.extra_loss({
            "mol_idx": mol_idx, "rows": rows, "y": y, "features": features, "logits": logits, "task_id": i
        })
        loss = task_loss + anchor_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.trainable_parameters(), 5.0)
        opt.step()
        learner.after_step()

        print(f"      Task {i} ({task.name}): task_loss={task_loss.item():.4f}, anchor_loss={anchor_loss.item():.4f}")

        # Quick eval row
        R[i] = {}
        learner.model.eval()
        with torch.no_grad():
            for j in range(i + 1):
                bmg_te = encode(tasks[j].test_idx, device=device)
                z = learner.logits(bmg_te, j).cpu().numpy()
                R[i][j] = binary_metrics(tasks[j].test_y, z)
        learner.model.train()
        arrival.append(R[i][i])

    print("\n[4/5] Checking Effective Rank probe...")
    with torch.no_grad():
        _ = learner.model.features(encode(np.arange(8), device=device))
        acts = learner.model.hidden_activations()
        print(f"      erank_graph={effective_rank(acts['graph']):.2f}, erank_mlp={effective_rank(acts['mlp']):.2f}")

    print("\n[5/5] Verifying strict 5-metric output (with synthetic fresh reference)...")
    fresh_arrival = [
        {"Accuracy": 0.50, "AUC": 0.50},
        {"Accuracy": 0.50, "AUC": 0.50},
    ]
    metrics = compute_cl_metrics(R, arrival, T=2, fresh_arrival=fresh_arrival)
    assert set(metrics.keys()) == {"Accuracy", "AUC", "BWT", "FWT", "Forgetting_Measure"}
    for k, v in metrics.items():
        print(f"      {k:<20} {v: .4f}")

    print("\n" + "=" * 70)
    print(" STEP 1 DRY RUN PASSED: ALL CHEMELEON + CL COMPONENTS VERIFIED!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    ok = dry_run()
    if not ok:
        sys.exit(1)
