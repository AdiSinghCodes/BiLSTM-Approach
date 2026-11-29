"""SMILES -> token ids, with a chemistry-aware regex.

Splitting SMILES character by character breaks two-character atoms: 'Cl' becomes 'C' + 'l', and '[NH+]'
becomes six meaningless tokens. The regex below is the standard one from Schwaller et al. (2019); it keeps
bracket atoms, two-letter elements and ring-closure numbers above 9 ('%10') together.

Vocabulary is built from the training molecules only. Anything unseen at test time maps to <unk> - a token
you never trained an embedding for is worse than useless, it is random.
"""
import re

import numpy as np
import torch

PATTERN = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>>?|\*|\$|%[0-9]{2}|[0-9])"
)

PAD, UNK = 0, 1


def tokenize(smiles):
    return PATTERN.findall(smiles)


class SmilesVocab:
    def __init__(self, smiles_list, min_count=1):
        counts = {}
        for s in smiles_list:
            for t in tokenize(s):
                counts[t] = counts.get(t, 0) + 1
        toks = sorted([t for t, c in counts.items() if c >= min_count])
        self.itos = ["<pad>", "<unk>"] + toks
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode_one(self, smiles, max_len):
        ids = [self.stoi.get(t, UNK) for t in tokenize(smiles)][:max_len]
        return ids + [PAD] * (max_len - len(ids))


class SmilesEncoder:
    """Holds every molecule already tokenised, so training just indexes a tensor."""

    def __init__(self, smiles, train_smiles=None, max_len=None, min_count=1):
        self.vocab = SmilesVocab(train_smiles if train_smiles is not None else smiles, min_count)
        lens = [len(tokenize(s)) for s in smiles]
        # 99th percentile, not the maximum: one 400-token molecule should not set the length for all 40k
        self.max_len = int(max_len or min(np.percentile(lens, 99), 256))
        self.ids = torch.tensor([self.vocab.encode_one(s, self.max_len) for s in smiles], dtype=torch.long)
        print(f"[tok] vocab {len(self.vocab)} tokens | max_len {self.max_len} "
              f"| {(np.asarray(lens) > self.max_len).mean() * 100:.1f}% of molecules truncated")

    def __call__(self, idx):
        return self.ids[idx]
