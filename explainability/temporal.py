import torch
def temporal_evidence(output: dict) -> torch.Tensor: return output["concept_sparse"][0].detach().cpu()
