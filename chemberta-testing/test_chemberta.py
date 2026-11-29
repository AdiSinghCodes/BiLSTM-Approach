"""Test ChemBERTa model downloading, input tokenization, and output predictions."""
import os
import sys

# Force pure PyTorch backend, bypass any broken local TensorFlow protobuf bindings
os.environ["USE_TORCH"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoModel

MODEL_NAME = "DeepChem/ChemBERTa-77M-MLM"

def test_chemberta():
    print(f"[1/3] Loading tokenizer and model from Hugging Face: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model_mlm = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)
    model_base = AutoModel.from_pretrained(MODEL_NAME)
    print("      ✓ Successfully loaded ChemBERTa tokenizer and weights!")

    # Test 1: Masked token prediction (Native ChemBERTa task)
    print("\n[2/3] Testing Native ChemBERTa Task: Fill-in-the-blank (Masked Language Modeling)...")
    # Aspirin with one ring carbon masked
    masked_smiles = "CC(=O)Oc1[MASK]cccc1C(=O)O"
    print(f"      Input SMILES with mask: {masked_smiles}")
    
    inputs = tokenizer(masked_smiles, return_tensors="pt")
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
    
    with torch.no_grad():
        logits = model_mlm(**inputs).logits
    
    mask_token_logits = logits[0, mask_token_index, :]
    top_5_tokens = torch.topk(mask_token_logits, 5, dim=1).indices[0].tolist()
    
    print("      Top predictions for [MASK]:")
    for i, token_id in enumerate(top_5_tokens, 1):
        token_str = tokenizer.decode([token_id]).strip()
        prob = torch.softmax(mask_token_logits, dim=-1)[0, token_id].item()
        print(f"        {i}. '{token_str}' (confidence: {prob*100:.2f}%)")

    # Test 2: Feature extraction / Hidden state representations (For our CL integration)
    print("\n[3/3] Testing Representation Extraction (Embeddings for Continual Learning)...")
    sample_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CC(C)CCCC(C)CCO"          # Fragrance alcohol
    ]
    inputs_batch = tokenizer(sample_smiles, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model_base(**inputs_batch)
    
    hidden_states = outputs.last_hidden_state
    cls_embeddings = hidden_states[:, 0, :]
    
    print(f"      Input Batch Size: {len(sample_smiles)}")
    print(f"      Hidden States Shape: {tuple(hidden_states.shape)}  (Batch, Tokens, Hidden_Dim=384)")
    print(f"      [CLS] Feature Vector Shape: {tuple(cls_embeddings.shape)}  (Batch, 384)")
    
    assert cls_embeddings.shape == (2, 384), "Unexpected embedding dimension!"
    print("      ✓ Feature representations extracted successfully with correct dimensions!")
    
    print("\n" + "=" * 60)
    print(" ChemBERTa STATUS: WORKING PROPERLY (YES)")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = test_chemberta()
    if not success:
        sys.exit(1)
