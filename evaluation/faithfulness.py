"""Multi-action deletion and intervention evaluation on supplied datasets."""
from pathlib import Path
from typing import Dict, Iterable
import json, numpy as np, torch
from synthetic_data import SyntheticDrivingDataset, CONCEPT_NAMES
from .deletion import deletion_auc, deletion_curve
from .intervention import intervene_concepts

def evaluate_faithfulness(model, n_examples: int = 200, seed: int = 43, actions: Iterable[str] = ("steering","brake","lane_change"), output_dir: str = "results") -> Dict:
    dataset = SyntheticDrivingDataset(n_examples, seed); loader = torch.utils.data.DataLoader(dataset, batch_size=1); rng = np.random.default_rng(seed); report = {"dataset":"synthetic", "n_examples":n_examples, "actions":{}}
    cached = list(loader)
    for action in actions:
        ranked, random = [], []
        with torch.no_grad():
            for batch in cached:
                out = model(batch["frames"],batch["lang_ids"]); full = torch.cat([out["concept_sparse"][0,-1],out["factor_sparse"][0,-1]])
                order = torch.argsort(full.abs(),descending=True).tolist(); random_order = list(range(len(full))); rng.shuffle(random_order)
                ranked.append(deletion_curve(model,full,order,action)); random.append(deletion_curve(model,full,random_order,action))
        ra, xa = deletion_auc(ranked), deletion_auc(random); report["actions"][action] = {"ilrm_deletion_auc":ra,"random_deletion_auc":xa,"faithfulness_margin":ra-xa}
    interventions = intervene_concepts(model, cached, "brake")
    expected = {"pedestrian_intent":-1, "traffic_light_state":1}; signs = [(name,x) for name,values in interventions.items() if name in expected for x in values if abs(x)>1e-4]
    agreement = sum(int(np.sign(x)==expected[name]) for name,x in signs) / len(signs) if signs else None
    report["intervention"] = {"action":"brake", "mean_delta_by_concept":{name:(float(np.mean(values)) if values else None) for name,values in interventions.items()}, "directional_agreement":agreement, "note":"Intervention-based faithfulness on synthetic data; direction is specified only for concepts with a declared expected sign."}
    path=Path(output_dir); path.mkdir(parents=True,exist_ok=True); (path/"faithfulness.json").write_text(json.dumps(report,indent=2)); (path/"intervention_results.json").write_text(json.dumps(report["intervention"],indent=2)); return report
