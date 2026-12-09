import torch
def spatial_saliency(model, frames: torch.Tensor, lang_ids: torch.Tensor, concept_index: int) -> torch.Tensor:
    """Gradient saliency for the final-frame selected concept; attribution only."""
    x = frames.unsqueeze(0).detach().clone().requires_grad_(True); ids = lang_ids.unsqueeze(0)
    out = model(x, ids); model.zero_grad(); out["concept_sparse"][0, -1, concept_index].backward()
    return x.grad[0, -1].abs().sum(0).detach()
