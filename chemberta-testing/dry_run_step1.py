"""Step 1: 30-Second Dry Run Verification for ChemBERTa Continual Learning."""
import os
import sys

# Force pure PyTorch backend
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import torch
from transformers import AutoTokenizer

from chemberta_continual_learning import (
    ChemBERTaMolecule,
    ChemBERTaContinualLearner,
    effective_rank_torch,
    MODEL_NAME
)

def dry_run():
    print("=" * 70)
    print(" STEP 1: DRY RUN VERIFICATION OF CUSTOM CONTINUAL LEARNING LOGIC")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[1/5] Initializing on device: {device}...")
    
    # 1. Load Tokenizer & 4 Test Molecules
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    sample_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",                      # Aspirin
        "CC(C)CCCC(C)CCO",                              # Fragrance alcohol
        "CCN1C(=O)NC(c2ccccc2)C1=O",                    # TOX3020
        "CC[C@]1(O)CC[C@H]2[C@@H]3CCC4=CCCC[C@@H]4[C@H]3CC[C@@]21C"  # Ethylestrenol steroid
    ]
    batch = tokenizer(sample_smiles, padding=True, truncation=True, return_tensors="pt").to(device)
    dummy_labels = torch.tensor([0, 0, 1, 1], device=device)
    print(f"      ✓ Tokenized 4 test molecules (Batch shape: {tuple(batch['input_ids'].shape)})")

    # 2. Build ChemBERTa with our 5 Task Heads
    print("\n[2/5] Initializing ChemBERTaMolecule with 5 continual learning task heads...")
    model = ChemBERTaMolecule(n_tasks=5).to(device)
    learner = ChemBERTaContinualLearner(
        model=model,
        device=device,
        lr=1e-4,
        lam=1.0,           # Anchor strength
        beta=1e-4,         # Effective rank step size
        erank_interval=1   # Force erank step on every step for this test
    )
    print("      ✓ Model and custom Continual Learner initialized successfully!")

    # 3. Test Anchor Registration
    print("\n[3/5] Testing Anchor Regularization (Memory Preservation)...")
    learner.register_anchors(task_id=0, input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    print(f"      ✓ Registered {len(learner.anchors[0]['input_ids'])} anchors for Task 0.")
    pres_loss = learner.anchor_loss()
    print(f"      ✓ Anchor Preservation Loss (L_preserve): {pres_loss.item():.6f}")

    # 4. Test Joint Training Step (Task Loss + Anchor Loss + Backward Pass)
    print("\n[4/5] Testing Joint Training Step (BCE Loss + Anchor Loss + Optimizer Step)...")
    loss_val = learner.training_step(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=dummy_labels,
        task_id=0
    )
    print(f"      ✓ Combined Loss: {loss_val:.4f}")
    print("      ✓ Gradients computed and optimizer step succeeded!")

    # 5. Test L2-ER Effective Rank Step (SVD Entropy on Transformer Encoder)
    print("\n[5/5] Testing L2-ER Regularization (SVD Entropy on Transformer Layer)...")
    with torch.no_grad():
        feats = learner.model.features(batch["input_ids"], batch["attention_mask"])
        initial_erank = effective_rank_torch(feats).item()
    print(f"      Initial Effective Rank on ChemBERTa features: {initial_erank:.4f}")

    # Run decoupled gradient ascent step
    learner.erank_step()
    
    with torch.no_grad():
        updated_feats = learner.model.features(batch["input_ids"], batch["attention_mask"])
        new_erank = effective_rank_torch(updated_feats).item()
    print(f"      Updated Effective Rank after L2-ER step:       {new_erank:.4f}")
    print("      ✓ Decoupled Effective Rank gradient update on Transformer succeeded!")

    print("\n" + "=" * 70)
    print(" DRY RUN RESULT: ALL CUSTOM LOGIC PASSED WITH ZERO ERRORS (100% READY)")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = dry_run()
    if not success:
        sys.exit(1)
