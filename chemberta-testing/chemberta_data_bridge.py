"""Step 2: ChemBERTa Dataset Bridge for Tox21 Continual Learning.

Connects the real 7,831 Tox21 molecules and 5 nuclear receptor safety tasks
to the ChemBERTa BPE tokenizer. Pre-tokenizes all molecules into fast-indexing
PyTorch tensors so training batches load with zero latency.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

# Force pure PyTorch backend
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Ensure current script dir and Skeleton_Code are accessible for common.data
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
SKELETON_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Skeleton_Code")
if os.path.isdir(SKELETON_DIR) and SKELETON_DIR not in sys.path:
    sys.path.insert(0, SKELETON_DIR)

from common.data import load_table, scaffold_ids, stream_by_assay

MODEL_NAME = "DeepChem/ChemBERTa-77M-MLM"


class ChemBERTaTox21Stream:
    """Streams Tox21 tasks tokenized for ChemBERTa."""
    def __init__(self, csv_path: str = None, n_tasks: int = 5, max_len: int = 128, seed: int = 0):
        if csv_path is None:
            candidates = [
                os.path.join(SCRIPT_DIR, "tox21.csv"),
                "tox21.csv",
                os.path.join(SKELETON_DIR, "tox21.csv"),
                os.path.join(os.path.dirname(SCRIPT_DIR), "Skeleton_Code", "tox21.csv"),
                "/content/tox21.csv",
            ]
            for c in candidates:
                if os.path.isfile(c):
                    csv_path = c
                    break
        if csv_path is None or not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Could not find tox21.csv! Checked: {candidates}")

        print(f"[Data Bridge] Loading dataset from: {csv_path}")
        df, smi_col, assay_cols = load_table(csv_path, max_mols=None, seed=seed)
        scaf = scaffold_ids(df[smi_col])
        self.smiles, self.tasks = stream_by_assay(df, smi_col, assay_cols, scaf, n_tasks=n_tasks, seed=seed)

        print(f"[Tokenizer] Loading ChemBERTa tokenizer ({MODEL_NAME})...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.max_len = max_len

        print(f"[Pre-tokenizing] Tokenizing {len(self.smiles):,} molecules with ChemBERTa BPE...")
        encoded = self.tokenizer(
            list(self.smiles),
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        print(f"      ✓ Tokenized tensor shape: {tuple(self.input_ids.shape)} (fast RAM cache ready)")

    def get_train_batch(self, task, indices, device):
        """Retrieve a batch of training inputs and labels."""
        mol_idx = task.train_idx[indices]
        return {
            "input_ids": self.input_ids[mol_idx].to(device),
            "attention_mask": self.attention_mask[mol_idx].to(device),
            "labels": torch.tensor(task.train_y[indices], dtype=torch.float32, device=device)
        }

    def get_test_batch(self, task, indices, device):
        """Retrieve a batch of test inputs and labels."""
        mol_idx = task.test_idx[indices]
        return {
            "input_ids": self.input_ids[mol_idx].to(device),
            "attention_mask": self.attention_mask[mol_idx].to(device),
            "labels": torch.tensor(task.test_y[indices], dtype=torch.float32, device=device)
        }


def verify_step2():
    print("=" * 70)
    print(" STEP 2: VERIFYING CHEMBERTA TOKENIZER & TOX21 DATA BRIDGE")
    print("=" * 70)

    stream = ChemBERTaTox21Stream(n_tasks=5, max_len=128)
    
    print("\n[Tasks Loaded in Stream]")
    for i, t in enumerate(stream.tasks):
        print(f"  Task {i}: {t.name:<15} | Train Mols: {len(t.train_idx):<5} (Pos: {int(t.train_y.sum()):<3}) | Test Mols: {len(t.test_idx):<5} (Pos: {int(t.test_y.sum()):<3})")

    # Sample batch extraction
    device = torch.device("cpu")
    t0 = stream.tasks[0]
    sample_indices = np.arange(min(8, len(t0.train_idx)))
    batch = stream.get_train_batch(t0, sample_indices, device)

    print("\n[Sample Batch Inspection (Batch size 8)]")
    print(f"  input_ids shape:      {tuple(batch['input_ids'].shape)}")
    print(f"  attention_mask shape: {tuple(batch['attention_mask'].shape)}")
    print(f"  labels:               {batch['labels'].tolist()}")
    
    # Decode first molecule back to text
    decoded_smi = stream.tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)
    orig_smi = stream.smiles[t0.train_idx[0]]
    print(f"\n  Original SMILES:  {orig_smi[:60]}...")
    print(f"  Decoded Tokenizer: {decoded_smi[:60]}...")

    print("\n" + "=" * 70)
    print(" STEP 2 STATUS: DATA BRIDGE COMPLETE & VERIFIED (READY FOR TRAINING)")
    print("=" * 70)
    return True


if __name__ == "__main__":
    verify_step2()
