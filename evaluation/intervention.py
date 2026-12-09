from typing import Dict, List
import torch
from synthetic_data import CONCEPT_NAMES
def intervene_concepts(model, loader, action: str = "brake") -> Dict[str, List[float]]:
    results = {name: [] for name in CONCEPT_NAMES}
    with torch.no_grad():
        for batch in loader:
            out = model(batch["frames"], batch["lang_ids"]); concepts, factors = out["concept_sparse"][0,-1], out["factor_sparse"][0,-1]
            base = torch.cat([concepts, factors]); base_action = _action(model, base, action)
            for i in (concepts.abs() > 1e-6).nonzero().flatten().tolist():
                changed = concepts.clone(); changed[i] = 0; results[CONCEPT_NAMES[i]].append(_action(model, torch.cat([changed,factors]), action) - base_action)
    return results
def _action(model, sparse: torch.Tensor, action: str) -> float:
    s,b,l = model.action_head(sparse.unsqueeze(0)); return float({"steering":s.item(),"brake":b.item(),"lane_change":torch.softmax(l,-1).max().item()}[action])
