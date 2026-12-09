import numpy as np
import torch
import json
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import InterpretableVLA
from synthetic_data import SyntheticDrivingDataset, CONCEPT_NAMES

PRIMARY = "#1B3A5C"
ACCENT2 = "#C44536"
GREY = "#5A5A5A"


def load_model(path="checkpoints/ilrm_vla.pt"):
    model = InterpretableVLA()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 1. Concept intervention test
# ---------------------------------------------------------------------------
def concept_intervention_test(model, n_examples=200, seed=42):
    """For each validation example, find the example's single strongest
    active concept, zero it out in the sparse vector fed to the action
    head, and record how much brake/steering change. Report average
    |change| per concept, and whether the sign of change matches the
    concept's intuitive causal role (e.g. zeroing pedestrian_intent should
    reduce predicted braking)."""
    ds = SyntheticDrivingDataset(n_examples, seed=seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=1)

    expected_brake_direction = {
        "pedestrian_intent": -1,     # zeroing it should DECREASE brake
        "traffic_light_state": +1,   # zeroing red-light signal (low value) is subtle; see note below
        "lead_vehicle_distance": 0,  # ambiguous sign, not tested for direction
    }

    deltas = {name: [] for name in CONCEPT_NAMES}
    agree_count, tested_count = 0, 0

    with torch.no_grad():
        for batch in loader:
            out = model(batch["frames"], batch["lang_ids"])
            concept_sparse_last = out["concept_sparse"][0, -1].clone()
            factor_sparse_last = out["factor_sparse"][0, -1].clone()
            base_sparse = torch.cat([concept_sparse_last, factor_sparse_last])
            base_brake = model.action_head(base_sparse.unsqueeze(0))[1].item()

            active_idx = (concept_sparse_last.abs() > 1e-6).nonzero(as_tuple=True)[0].tolist()
            for idx in active_idx:
                intervened = concept_sparse_last.clone()
                intervened[idx] = 0.0
                sparse_vec = torch.cat([intervened, factor_sparse_last]).unsqueeze(0)
                new_brake = model.action_head(sparse_vec)[1].item()
                delta = new_brake - base_brake
                deltas[CONCEPT_NAMES[idx]].append(delta)

                name = CONCEPT_NAMES[idx]
                if name in expected_brake_direction and expected_brake_direction[name] != 0:
                    tested_count += 1
                    expected_sign = expected_brake_direction[name]
                    actual_sign = np.sign(delta) if abs(delta) > 1e-4 else 0
                    if actual_sign == expected_sign:
                        agree_count += 1

    print("\n--- Concept intervention test (zero one concept -> change in brake prediction) ---")
    for name in CONCEPT_NAMES:
        if deltas[name]:
            arr = np.array(deltas[name])
            print(f"  {name:24s} n={len(arr):4d}  mean_delta_brake={arr.mean():+.4f}  "
                  f"mean_|delta|={np.abs(arr).mean():.4f}")
        else:
            print(f"  {name:24s} (never active in this sample)")

    if tested_count > 0:
        print(f"\nDirectional agreement with expected causal role: "
              f"{agree_count}/{tested_count} = {agree_count/tested_count:.1%}")
    return deltas


# ---------------------------------------------------------------------------
# 2. Deletion AUC: ranked (ILRM-guided) vs random deletion of concepts
# ---------------------------------------------------------------------------
def deletion_auc(model, n_examples=200, seed=43):
    ds = SyntheticDrivingDataset(n_examples, seed=seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=1)

    n_concepts_factors = None
    ranked_curves, random_curves = [], []

    rng = np.random.default_rng(seed)

    with torch.no_grad():
        for batch in loader:
            out = model(batch["frames"], batch["lang_ids"])
            concept_sparse_last = out["concept_sparse"][0, -1]
            factor_sparse_last = out["factor_sparse"][0, -1]
            full = torch.cat([concept_sparse_last, factor_sparse_last])
            n = full.shape[0]
            n_concepts_factors = n
            base_brake = model.action_head(full.unsqueeze(0))[1].item()

            # ranked order: delete largest |activation| first (this is the
            # ILRM's own attribution ranking -- what it claims matters most)
            ranked_order = torch.argsort(full.abs(), descending=True).tolist()
            random_order = list(range(n))
            rng.shuffle(random_order)

            def curve(order):
                vec = full.clone()
                vals = [model.action_head(vec.unsqueeze(0))[1].item()]
                for idx in order:
                    vec = vec.clone()
                    vec[idx] = 0.0
                    vals.append(model.action_head(vec.unsqueeze(0))[1].item())
                return vals

            ranked_curves.append(curve(ranked_order))
            random_curves.append(curve(random_order))

    ranked_curves = np.array(ranked_curves)     # [N, n+1]
    random_curves = np.array(random_curves)

    # deletion AUC = area under |brake(t) - brake(0)| curve as we delete;
    # for FAITHFUL attribution, ranked deletion should cause LARGER, FASTER
    # change than random deletion -> ranked should have HIGHER deletion AUC.
    def auc_of(curves):
        diffs = np.abs(curves - curves[:, :1])       # change from baseline
        return diffs.mean(axis=0)                     # mean curve over examples

    ranked_mean = auc_of(ranked_curves)
    random_mean = auc_of(random_curves)
    ranked_auc = np.trapezoid(ranked_mean) / (len(ranked_mean) - 1)
    random_auc = np.trapezoid(random_mean) / (len(random_mean) - 1)

    print(f"\n--- Deletion AUC (brake prediction, higher = more faithful ranking) ---")
    print(f"  ILRM-ranked deletion AUC : {ranked_auc:.4f}")
    print(f"  Random-order deletion AUC: {random_auc:.4f}")
    print(f"  Faithfulness margin      : {ranked_auc - random_auc:+.4f}  "
          f"({'ranking is informative' if ranked_auc > random_auc else 'NO advantage over random'})")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(ranked_mean))
    ax.plot(x, ranked_mean, color=ACCENT2, marker="o", markersize=3,
            label=f"ILRM-ranked deletion (AUC={ranked_auc:.3f})")
    ax.plot(x, random_mean, color=GREY, marker="o", markersize=3,
            label=f"Random-order deletion (AUC={random_auc:.3f})")
    ax.set_xlabel("Number of concept/factor units deleted", fontsize=9.5)
    ax.set_ylabel("Mean |change in predicted brake|", fontsize=9.5)
    ax.set_title("Deletion Curve: ILRM Attribution Ranking vs. Random\n"
                  "(computed on trained model + synthetic validation set)",
                  fontsize=10, color=PRIMARY)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("figs/faithfulness_deletion_auc.png", dpi=180)
    plt.close()
    print("Saved: figs/faithfulness_deletion_auc.png")

    return ranked_auc, random_auc


if __name__ == "__main__":
    model = load_model()
    deltas = concept_intervention_test(model)
    ranked_auc, random_auc = deletion_auc(model)
    os.makedirs("results/figures", exist_ok=True)
    report = {"dataset": "synthetic", "action": "brake", "ilrm_deletion_auc": ranked_auc,
              "random_deletion_auc": random_auc, "faithfulness_margin": ranked_auc-random_auc,
              "note": "Measured on the synthetic validation generator; not a real-driving result."}
    with open("results/faithfulness.json", "w") as handle:
        json.dump(report, handle, indent=2)
    with open("results/intervention_results.json", "w") as handle:
        json.dump({key: [float(x) for x in values] for key, values in deltas.items()}, handle, indent=2)
    shutil.copyfile("figs/faithfulness_deletion_auc.png", "results/figures/faithfulness_deletion_auc.png")
