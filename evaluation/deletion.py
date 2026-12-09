from typing import Iterable, List, Tuple
import numpy as np
import torch
def action_value(model, sparse: torch.Tensor, action: str) -> float:
    steering, brake, lane = model.action_head(sparse.unsqueeze(0))
    if action == "steering": return float(steering.item())
    if action == "brake": return float(brake.item())
    if action == "lane_change": return float(torch.softmax(lane, -1).max().item())
    raise ValueError(f"Unknown action: {action}")
def deletion_curve(model, sparse: torch.Tensor, order: Iterable[int], action: str) -> List[float]:
    baseline = action_value(model, sparse, action); values = [0.0]; edited = sparse.clone()
    for index in order:
        edited[index] = 0.0; values.append(abs(action_value(model, edited, action) - baseline))
    return values
def deletion_auc(curves: List[List[float]]) -> float:
    mean = np.asarray(curves, dtype=float).mean(0)
    integrator = getattr(np, "trapezoid", np.trapz)
    return float(integrator(mean, dx=1) / max(1, len(mean)-1))
