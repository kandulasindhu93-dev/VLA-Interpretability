"""Rendering helpers intentionally label maps as saliency/attribution."""
from pathlib import Path
from typing import Dict, Sequence
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from synthetic_data import CONCEPT_NAMES
def save_explanation_figures(frames, tokens: Sequence[str], saliency, token_scores, trace, output_dir: str, prefix: str = "web") -> Dict[str, str]:
    dest = Path(output_dir); dest.mkdir(parents=True, exist_ok=True)
    spatial, language, temporal = (dest / f"{prefix}_{x}.png" for x in ("spatial_saliency", "token_importance", "temporal_evidence"))
    fig, axes = plt.subplots(1,2,figsize=(7,3)); axes[0].imshow(np.clip(frames[-1].permute(1,2,0).numpy(),0,1)); axes[0].set_title("Frame 9"); axes[0].axis("off"); axes[1].imshow(saliency.numpy(),cmap="inferno"); axes[1].set_title("Gradient saliency (attribution)"); axes[1].axis("off"); fig.tight_layout(); fig.savefig(spatial,dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,2.4)); ax.bar(range(len(tokens)),token_scores[:len(tokens)].numpy()); ax.set_xticks(range(len(tokens))); ax.set_xticklabels(tokens,rotation=25,ha="right"); ax.set_ylabel("importance"); ax.set_title("Token attribution"); fig.tight_layout(); fig.savefig(language,dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,2.8));
    for i, name in enumerate(CONCEPT_NAMES):
        if trace[:,i].abs().max() > 1e-6: ax.plot(range(len(trace)),trace[:,i].numpy(),marker="o",ms=3,label=name)
    ax.set_xlabel("frame (nine-frame window)"); ax.set_ylabel("sparse activation"); ax.legend(fontsize=6,ncol=2); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(temporal,dpi=150); plt.close(fig)
    return {"spatial": spatial.name, "tokens": language.name, "temporal": temporal.name}
