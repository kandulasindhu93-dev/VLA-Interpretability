import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import InterpretableVLA
from synthetic_data import SyntheticDrivingDataset, CONCEPT_NAMES, sample_example

PRIMARY = "#1B3A5C"
ACCENT2 = "#C44536"
FIGDIR = "figs"
os.makedirs(FIGDIR, exist_ok=True)


def load_model(path="checkpoints/ilrm_vla.pt"):
    model = InterpretableVLA()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def explain_example(model, ex_tensors, lang_tokens):
    frames = ex_tensors["frames"].unsqueeze(0).clone().requires_grad_(False)
    lang_ids = ex_tensors["lang_ids"].unsqueeze(0)

    out = model(frames, lang_ids)
    concept_sparse_last = out["concept_sparse"][0, -1]     # [num_concepts]
    active_idx = (concept_sparse_last.abs() > 1e-6).nonzero(as_tuple=True)[0].tolist()

    print("\n--- Explanation payload for this decision ---")
    print(f"Predicted: steering={out['steering'].item():.3f}  "
          f"brake={out['brake'].item():.3f}  "
          f"lane_change={['left','keep','right'][out['lane_change_logits'].argmax(-1).item()]}")
    print("Active concepts (survived top-k sparsity gate):")
    for i in active_idx:
        print(f"    {CONCEPT_NAMES[i]:24s} strength={concept_sparse_last[i].item():+.3f}")

    # ---- 1. Spatial region saliency for the top active concept ----
    if active_idx:
        top_idx = active_idx[int(concept_sparse_last[active_idx].abs().argmax())]
    else:
        top_idx = int(concept_sparse_last.abs().argmax())
    top_name = CONCEPT_NAMES[top_idx]

    frames_g = ex_tensors["frames"].unsqueeze(0).clone().requires_grad_(True)
    out_g = model(frames_g, lang_ids)
    concept_val = out_g["concept_sparse"][0, -1, top_idx]
    model.zero_grad()
    if frames_g.grad is not None:
        frames_g.grad.zero_()
    concept_val.backward(retain_graph=True)
    grad = frames_g.grad[0, -1].abs().sum(dim=0).detach().numpy()   # [H, W] saliency for last frame

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6))
    last_frame_img = ex_tensors["frames"][-1].permute(1, 2, 0).numpy()
    axes[0].imshow(np.clip(last_frame_img, 0, 1))
    axes[0].set_title("Last frame (synthetic scene)", fontsize=9)
    axes[0].axis("off")
    im = axes[1].imshow(grad, cmap="inferno")
    axes[1].set_title(f"Spatial saliency for\n'{top_name}'", fontsize=9, color=ACCENT2)
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/explain_spatial_saliency.png", dpi=180)
    plt.close()

    # ---- 2. Action-relevant token map (gradient of top concept wrt token embeddings) ----
    lang_ids_b = ex_tensors["lang_ids"].unsqueeze(0)
    frames_b = ex_tensors["frames"].unsqueeze(0)
    # re-run with embedding hook to get gradient w.r.t. token embeddings
    model.zero_grad()
    h_seq, vis_grids, lang_seq, lang_emb = model.backbone(frames_b, lang_ids_b)
    lang_emb.retain_grad()
    concept_sparse2, factor_sparse2, concept_logits2, sparse_full2 = model.ilrm(h_seq)
    val2 = concept_sparse2[0, -1, top_idx]
    val2.backward()
    token_importance = lang_emb.grad[0].abs().sum(dim=-1).detach().numpy()   # [L]
    token_importance = token_importance / (token_importance.max() + 1e-8)

    fig, ax = plt.subplots(figsize=(7.5, 1.8))
    xs = np.arange(len(lang_tokens))
    ax.bar(xs, token_importance[:len(lang_tokens)], color=ACCENT2)
    ax.set_xticks(xs)
    ax.set_xticklabels(lang_tokens, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Token\nimportance", fontsize=8.5)
    ax.set_title(f"Action-relevant token map for '{top_name}'", fontsize=9.5, color=PRIMARY)
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/explain_token_map.png", dpi=180)
    plt.close()

    # ---- 3. Temporal evidence trace across the window ----
    concept_trace = out["concept_sparse"][0].detach().numpy()   # [T, num_concepts]
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    T = concept_trace.shape[0]
    for i in range(len(CONCEPT_NAMES)):
        series = concept_trace[:, i]
        if np.abs(series).max() > 1e-6:
            ax.plot(range(T), series, marker="o", markersize=3, label=CONCEPT_NAMES[i])
    ax.axvline(T - 1, color="black", linestyle=":", lw=1.2)
    ax.text(T - 1.05, ax.get_ylim()[1] * 0.9, "action\nframe", fontsize=7.5, ha="right")
    ax.set_xlabel("Frame index in window", fontsize=9)
    ax.set_ylabel("Concept activation\n(post sparsity gate)", fontsize=9)
    ax.set_title("Temporal evidence trace (real model output)", fontsize=10, color=PRIMARY)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/explain_temporal_trace.png", dpi=180)
    plt.close()

    print(f"\nSaved: {FIGDIR}/explain_spatial_saliency.png, "
          f"{FIGDIR}/explain_token_map.png, {FIGDIR}/explain_temporal_trace.png")
    return out, active_idx, top_idx


if __name__ == "__main__":
    model = load_model()
    rng = np.random.default_rng(123)
    # sample until we get an example with a pedestrian present (more interesting explanation)
    ex = sample_example(rng)
    while ex["raw_factors"]["ped_intent"] < 0.4:
        ex = sample_example(rng)

    ex_tensors = {
        "frames": torch.from_numpy(ex["frames"]),
        "lang_ids": torch.from_numpy(ex["lang_ids"]),
    }
    explain_example(model, ex_tensors, ex["lang_tokens"])
