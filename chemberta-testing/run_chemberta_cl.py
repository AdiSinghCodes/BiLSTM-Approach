"""Main Training Runner for ChemBERTa Continual Learning on Tox21.

Trains the 77-Million parameter ChemBERTa Transformer sequentially across the
5 Tox21 safety tasks using our custom Anchor Loss + Decoupled L2-ER Regularization.
Fills the evaluation matrix R[i][j] and saves 'chemberta_checkpoint.pt'.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

# Force pure PyTorch backend
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from chemberta_continual_learning import (
    ChemBERTaMolecule,
    ChemBERTaContinualLearner,
    effective_rank_torch,
    MODEL_NAME
)
from chemberta_data_bridge import ChemBERTaTox21Stream


def evaluate_task(model, stream, task, task_id, device, batch_size=128):
    """Evaluates model on held-out test split of task."""
    model.eval()
    all_preds, all_targets = [], []
    n_test = len(task.test_idx)

    with torch.no_grad():
        for i in range(0, n_test, batch_size):
            b_indices = np.arange(i, min(i + batch_size, n_test))
            batch = stream.get_test_batch(task, b_indices, device)
            logits = model(batch["input_ids"], batch["attention_mask"], task_id)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs)
            all_targets.extend(batch["labels"].cpu().numpy())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # Calculate metrics
    auc = float(roc_auc_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.5
    auprc = float(average_precision_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
    prevalence = float(y_true.mean())
    # Normalized AUPRC relative to random chance
    auprc_norm = (auprc - prevalence) / max(1.0 - prevalence, 1e-6)
    acc = float(((y_pred >= 0.5) == y_true).mean())

    model.train()
    return {
        "auc": auc,
        "auprc": auprc,
        "auprc_norm": max(0.0, auprc_norm),
        "acc": acc,
        "n": len(y_true),
        "pos": int(y_true.sum())
    }


def main():
    parser = argparse.ArgumentParser(description="Train ChemBERTa with Continual Learning on Tox21")
    parser.add_argument("--data", default=None, help="Path to tox21.csv (default: auto-find)")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs per task (default: 3)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--lam", type=float, default=1.0, help="Anchor preservation strength (default: 1.0)")
    parser.add_argument("--beta", type=float, default=1e-4, help="Effective rank step size (default: 1e-4)")
    parser.add_argument("--erank_interval", type=int, default=30, help="Steps between L2-ER updates")
    parser.add_argument("--out_dir", default="chemberta_results", help="Directory to save checkpoint")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using compute device: {device}")
    if torch.cuda.is_available():
        print(f"         GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()

    # 1. Load Data Stream
    stream = ChemBERTaTox21Stream(csv_path=args.data, n_tasks=5, max_len=128)
    n_tasks = len(stream.tasks)

    # 2. Initialize Model & Continual Learner
    model = ChemBERTaMolecule(n_tasks=n_tasks, pretrained_model=MODEL_NAME)
    learner = ChemBERTaContinualLearner(
        model=model,
        device=device,
        lr=args.lr,
        lam=args.lam,
        beta=args.beta,
        erank_interval=args.erank_interval
    )

    print("\n" + "=" * 70)
    print(" STARTING SEQUENTIAL CONTINUAL LEARNING STREAM")
    print(f" Tasks: 5 | Epochs/Task: {args.epochs} | Batch Size: {args.batch_size}")
    print(f" Anchor Strength (λ): {args.lam} | L2-ER Step Size (β): {args.beta}")
    print("=" * 70)

    R = {}          # Evaluation matrix: R[i][j] = test score on task j after training task i
    probes = []
    t_start = time.time()

    for i, task in enumerate(stream.tasks):
        print(f"\n>>> [Task {i+1}/{n_tasks}] TRAINING: {task.name} ({len(task.train_idx)} train, {int(task.train_y.sum())} pos)")
        
        n_train = len(task.train_idx)
        n_batches = int(np.ceil(n_train / args.batch_size))
        
        for epoch in range(args.epochs):
            perm = np.random.permutation(n_train)
            epoch_losses = []
            
            for b_idx in range(n_batches):
                b_indices = perm[b_idx * args.batch_size : (b_idx + 1) * args.batch_size]
                batch = stream.get_train_batch(task, b_indices, device)
                
                loss_val = learner.training_step(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    task_id=i
                )
                epoch_losses.append(loss_val)

            avg_loss = np.mean(epoch_losses)
            print(f"    Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f}")

        # Register anchors for this finished task so future tasks won't forget it!
        print(f"    [Anchor] Registering memory anchors for {task.name}...")
        anchor_indices = np.random.choice(n_train, min(64, n_train), replace=False)
        anc_batch = stream.get_train_batch(task, anchor_indices, device)
        learner.register_anchors(i, anc_batch["input_ids"], anc_batch["attention_mask"])

        # Measure Representation Diversity (Effective Rank)
        with torch.no_grad():
            anc_feats = learner.model.features(anc_batch["input_ids"], anc_batch["attention_mask"])
            erank_val = float(effective_rank_torch(anc_feats).item())
        probes.append({"after_task": i, "task_name": task.name, "effective_rank": erank_val})
        print(f"    [Probe] Representation Effective Rank: {erank_val:.2f}")

        # Evaluate model on EVERY task seen so far (constructing the R matrix!)
        R[i] = {}
        row_str = []
        for j in range(i + 1):
            eval_res = evaluate_task(learner.model, stream, stream.tasks[j], j, device)
            R[i][j] = eval_res
            row_str.append(f"{stream.tasks[j].name}: AUC {eval_res['auc']:.3f}")
        print("    [Evaluation]: " + " | ".join(row_str))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = (time.time() - t_start) / 60.0
    print("\n" + "=" * 70)
    print(f" TRAINING COMPLETED IN {total_time:.2f} MINUTES")
    print("=" * 70)

    # Calculate Continual Learning Summary Metrics
    # ACC: Final average accuracy across all 5 tasks
    final_aucs = [R[n_tasks - 1][j]["auc"] for j in range(n_tasks)]
    final_auprcs = [R[n_tasks - 1][j]["auprc_norm"] for j in range(n_tasks)]
    acc_auc = float(np.mean(final_aucs))
    acc_auprc = float(np.mean(final_auprcs))

    # BWT (Backward Transfer): How much was remembered vs forgotten
    bwt_list = [R[n_tasks - 1][j]["auc"] - R[j][j]["auc"] for j in range(n_tasks - 1)]
    bwt_auc = float(np.mean(bwt_list))

    print("\n[FINAL CONTINUAL LEARNING METRICS]")
    print(f"  ACC (Average ROC-AUC):      {acc_auc:.4f}")
    print(f"  ACC (Average AUPRC_norm):   {acc_auprc:.4f}")
    print(f"  BWT (Backward Transfer):    {bwt_auc:+.4f}  (Near 0.0 = Zero Forgetting!)")
    print(f"  Final Effective Rank:       {probes[-1]['effective_rank']:.2f}")

    # Save Checkpoint & Results
    ckpt_path = os.path.join(args.out_dir, "chemberta_checkpoint.pt")
    torch.save({
        "state_dict": learner.model.state_dict(),
        "tasks": [t.name for t in stream.tasks],
        "config": vars(args),
        "metrics": {"ACC_auc": acc_auc, "BWT_auc": bwt_auc, "R": R, "probes": probes}
    }, ckpt_path)
    print(f"\n✓ Saved trained model checkpoint to: {ckpt_path}")

    summary_path = os.path.join(args.out_dir, "chemberta_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "ACC_auc": acc_auc,
            "ACC_auprc_norm": acc_auprc,
            "BWT_auc": bwt_auc,
            "R": R,
            "probes": probes,
            "time_minutes": total_time
        }, f, indent=2)
    print(f"✓ Saved summary evaluation metrics to: {summary_path}")


if __name__ == "__main__":
    main()
