"""Frozen sequence embeddings used by the released Cadense estimators."""

import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ESM_REPOSITORY = "facebook/esm2_t33_650M_UR50D"
ESM_REVISION = "08e4846e537177426273712802403f7ba8261b6c"


class FrozenESM2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(ESM_REPOSITORY, revision=ESM_REVISION, do_lower_case=False)
        self.model = EsmForMaskedLM.from_pretrained(ESM_REPOSITORY, revision=ESM_REVISION, use_safetensors=True)

    @torch.no_grad()
    def embed_sequence(self, sequence: str) -> torch.Tensor:
        ids = self.tokenizer(sequence, return_tensors="pt")["input_ids"].to(self.model.device)
        return self.model(input_ids=ids, output_hidden_states=True).hidden_states[-1][:, 1:-1]
