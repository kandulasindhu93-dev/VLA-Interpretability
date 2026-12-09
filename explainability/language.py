from typing import List
import torch
def token_importance(model, frames: torch.Tensor, lang_ids: torch.Tensor, concept_index: int) -> torch.Tensor:
    h, _, _, embeddings = model.backbone(frames.unsqueeze(0), lang_ids.unsqueeze(0)); embeddings.retain_grad(); concepts, _, _, _ = model.ilrm(h)
    model.zero_grad(); concepts[0, -1, concept_index].backward(); values = embeddings.grad[0].abs().sum(-1)
    return values / (values.max() + 1e-8)
