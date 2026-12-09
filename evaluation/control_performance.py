"""Control metrics only for labels supplied by a dataset; never synthesizes them."""
from typing import Dict
import torch
def evaluate_control_performance(model, loader, dataset_name: str = "synthetic") -> Dict[str, object]:
    total=0; steer=brake=0.; lane_correct=0
    with torch.no_grad():
        for batch in loader:
            required={"steering","brake","lane_change","frames","lang_ids"}
            if not required.issubset(batch): return {"dataset":dataset_name,"status":"Not evaluated: required control labels unavailable."}
            out=model(batch["frames"],batch["lang_ids"]); n=len(batch["steering"]); total+=n; steer += (out["steering"]-batch["steering"]).abs().sum().item(); brake += (out["brake"]-batch["brake"]).abs().sum().item(); lane_correct += (out["lane_change_logits"].argmax(-1)==batch["lane_change"]).sum().item()
    return {"dataset":dataset_name,"status":"evaluated","steering_mae":steer/total,"brake_mae":brake/total,"lane_change_accuracy":lane_correct/total,"trajectory_deviation":"Not evaluated: unavailable.","unsafe_event_proxy":"Not evaluated: unavailable."}
