from typing import Dict, List, Tuple
import torch
from synthetic_data import CONCEPT_NAMES
def select_concept(output: Dict[str, torch.Tensor]) -> int:
    values = output["concept_sparse"][0, -1]
    return int(values.abs().argmax().item())
def concept_payload(output: Dict[str, torch.Tensor]) -> List[Dict[str, float]]:
    values = output["concept_sparse"][0, -1].detach().cpu()
    return [{"name": name, "strength": round(float(values[i]), 4), "action_relevance": round(float(abs(values[i])), 4)} for i, name in enumerate(CONCEPT_NAMES) if abs(float(values[i])) > 1e-6]
