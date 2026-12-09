"""
train.py
--------
Trains InterpretableVLA on the synthetic dataset with:
    L = L_action + lambda_concept * L_concept + lambda_sparse * ||sparse||_1
matching the objective in Section 3.2 of the design report.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from model import InterpretableVLA
from synthetic_data import SyntheticDrivingDataset, CONCEPT_NAMES

LAMBDA_CONCEPT = 1.0
LAMBDA_SPARSE = 1e-3


def compute_loss(out, batch):
    l_steer = F.smooth_l1_loss(out["steering"], batch["steering"])
    l_brake = F.smooth_l1_loss(out["brake"], batch["brake"])
    l_lane = F.cross_entropy(out["lane_change_logits"], batch["lane_change"]) if "lane_change" in batch else torch.zeros((), device=l_steer.device)
    l_action = l_steer + l_brake + l_lane

    # Concept supervision on the FINAL frame's concept logits against the
    # known ground-truth latent factors (available because data is synthetic).
    if "concept_labels" in batch:
        concept_pred_last = out["concept_logits"][:, -1]
        l_concept = F.mse_loss(torch.sigmoid(concept_pred_last), batch["concept_labels"])
    else:
        l_concept = torch.zeros((), device=l_steer.device)

    l_sparse = out["sparse_full"].abs().mean()

    total = l_action + LAMBDA_CONCEPT * l_concept + LAMBDA_SPARSE * l_sparse
    return total, dict(action=l_action.item(), steer=l_steer.item(), brake=l_brake.item(),
                        lane=l_lane.item(), concept=l_concept.item(), sparse=l_sparse.item())


def evaluate(model, loader):
    model.eval()
    tot, n = 0.0, 0
    steer_err, brake_err, lane_acc = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in loader:
            out = model(batch["frames"], batch["lang_ids"])
            loss, parts = compute_loss(out, batch)
            bs = batch["steering"].shape[0]
            tot += loss.item() * bs
            n += bs
            steer_err += F.l1_loss(out["steering"], batch["steering"], reduction="sum").item()
            brake_err += F.l1_loss(out["brake"], batch["brake"], reduction="sum").item()
            if "lane_change" in batch:
                lane_acc += (out["lane_change_logits"].argmax(-1) == batch["lane_change"]).sum().item()
    model.train()
    return dict(loss=tot / n, steer_mae=steer_err / n, brake_mae=brake_err / n,
                lane_acc=lane_acc / n)


def main(epochs=15, batch_size=32, n_train=2000, n_val=400, seed=0, lr=1e-3):
    torch.manual_seed(seed)
    train_ds = SyntheticDrivingDataset(n_train, seed=seed)
    val_ds = SyntheticDrivingDataset(n_val, seed=seed + 1)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)

    model = InterpretableVLA()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for batch in train_loader:
            opt.zero_grad()
            out = model(batch["frames"], batch["lang_ids"])
            loss, parts = compute_loss(out, batch)
            loss.backward()
            opt.step()
            epoch_losses.append(parts)

        val_metrics = evaluate(model, val_loader)
        avg = {k: float(np.mean([p[k] for p in epoch_losses])) for k in epoch_losses[0]}
        print(f"epoch {epoch:2d} | train action={avg['action']:.4f} concept={avg['concept']:.4f} "
              f"sparse={avg['sparse']:.4f} | val loss={val_metrics['loss']:.4f} "
              f"steer_mae={val_metrics['steer_mae']:.3f} brake_mae={val_metrics['brake_mae']:.3f} "
              f"lane_acc={val_metrics['lane_acc']:.3f}")
        history.append(dict(epoch=epoch, **avg, **{f"val_{k}": v for k, v in val_metrics.items()}))

    torch.save(model.state_dict(), "checkpoints/ilrm_vla.pt")
    import json
    with open("checkpoints/train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Saved checkpoint to checkpoints/ilrm_vla.pt")
    return model, history


def train_indian_roads(root="data/real_driving/indian_dataset", epochs=3, batch_size=16,
                       max_samples=6000, seed=0, lr=1e-3):
    """Fine-tune control heads on the downloaded Kaggle real-road dataset.

    Steering and brake are supervised; lane-change and concept metrics are not
    reported because the dataset does not provide those labels.
    """
    from data.indian_roads_dataset import IndianRoadsDataset
    torch.manual_seed(seed)
    full = IndianRoadsDataset(root)
    usable = min(len(full), max_samples)
    split = int(usable * 0.8)
    train_ds = torch.utils.data.Subset(full, range(split))
    val_ds = torch.utils.data.Subset(full, range(split, usable))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)
    model = InterpretableVLA()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for batch in train_loader:
            opt.zero_grad(); out = model(batch["frames"], batch["lang_ids"])
            loss, parts = compute_loss(out, batch); loss.backward(); opt.step(); losses.append(parts)
        metrics = evaluate(model, val_loader)
        avg = {key: float(np.mean([item[key] for item in losses])) for key in losses[0]}
        print(f"epoch {epoch:2d} | train action={avg['action']:.4f} | val steer_mae={metrics['steer_mae']:.3f} brake_mae={metrics['brake_mae']:.3f}")
        history.append(dict(epoch=epoch, **avg, **{f"val_{key}": value for key, value in metrics.items()}))
    torch.save(model.state_dict(), "checkpoints/ilrm_vla_indian_roads.pt")
    print("Saved real-data checkpoint to checkpoints/ilrm_vla_indian_roads.pt")
    return model, history


if __name__ == "__main__":
    main()
