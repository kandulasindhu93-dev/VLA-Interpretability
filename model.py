"""
model.py
--------
Small, CPU-trainable VLA backbone with the Interpretable Latent Reasoning
Module (ILRM) from Section 3 of the design report, wired as a genuine
architectural bottleneck: the action heads consume ONLY the sparse ILRM
output, never the raw fused hidden state, so any concept with zero
activation is provably irrelevant to the predicted action.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from synthetic_data import NUM_CONCEPTS, CONCEPT_NAMES, MAX_LANG_LEN
from synthetic_data import VOCAB

VOCAB_SIZE = len(VOCAB)


class VisionEncoder(nn.Module):
    """Small CNN producing a spatial feature grid (kept, for saliency) and a
    pooled embedding per frame."""

    def __init__(self, out_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),   # 16x16
            nn.Conv2d(32, out_dim, 3, stride=2, padding=1), nn.ReLU(),  # 8x8
        )
        self.out_dim = out_dim

    def forward(self, frame):                      # frame: [B, 3, H, W]
        grid = self.conv(frame)                     # [B, C, 8, 8]
        pooled = grid.mean(dim=[2, 3])               # [B, C]
        return pooled, grid


class LanguageEncoder(nn.Module):
    def __init__(self, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.out_dim = hidden_dim

    def forward(self, lang_ids):                    # [B, L]
        emb = self.embed(lang_ids)                   # [B, L, E]
        out, h_n = self.gru(emb)                      # out: [B, L, H]
        pooled = h_n[-1]                               # [B, H]
        return pooled, out, emb


class VLABackbone(nn.Module):
    """Fuses per-frame vision embeddings over a temporal window with a
    pooled language embedding, via a GRU over time, producing a fused
    hidden state h_t for every frame in the window."""

    def __init__(self, vision_dim=64, lang_dim=64, fused_dim=96):
        super().__init__()
        self.vision_enc = VisionEncoder(out_dim=vision_dim)
        self.lang_enc = LanguageEncoder(hidden_dim=lang_dim)
        self.fuse_proj = nn.Linear(vision_dim + lang_dim, fused_dim)
        self.temporal_gru = nn.GRU(fused_dim, fused_dim, batch_first=True)
        self.fused_dim = fused_dim

    def forward(self, frames, lang_ids):
        # frames: [B, T, 3, H, W], lang_ids: [B, L]
        B, T = frames.shape[0], frames.shape[1]
        lang_pooled, lang_seq, lang_emb = self.lang_enc(lang_ids)   # [B, Hl]

        vis_pooled_list, vis_grids = [], []
        for t in range(T):
            pooled, grid = self.vision_enc(frames[:, t])   # [B, Hv], [B, C, 8, 8]
            vis_pooled_list.append(pooled)
            vis_grids.append(grid)
        vis_pooled = torch.stack(vis_pooled_list, dim=1)     # [B, T, Hv]
        vis_grids = torch.stack(vis_grids, dim=1)             # [B, T, C, 8, 8]
        # Explicit frame-to-frame visual change gives the temporal GRU a motion cue
        # while preserving the trained projection dimensions and checkpoint format.
        vis_delta = torch.zeros_like(vis_pooled)
        vis_delta[:, 1:] = vis_pooled[:, 1:] - vis_pooled[:, :-1]
        vis_temporal = vis_pooled + 0.5 * vis_delta

        lang_rep = lang_pooled.unsqueeze(1).expand(-1, T, -1)  # [B, T, Hl]
        fused_in = torch.cat([vis_temporal, lang_rep], dim=-1)    # [B, T, Hv+Hl]
        fused = F.relu(self.fuse_proj(fused_in))                  # [B, T, fused_dim]
        h_seq, _ = self.temporal_gru(fused)                        # [B, T, fused_dim]
        return h_seq, vis_grids, lang_seq, lang_emb


class ILRM(nn.Module):
    """Interpretable Latent Reasoning Module: mandatory concept + sparse
    factor bottleneck. Action heads downstream see ONLY the sparse output."""

    def __init__(self, hidden_dim, num_concepts=NUM_CONCEPTS, num_factors=4, top_k=4):
        super().__init__()
        self.concept_probe = nn.Linear(hidden_dim, num_concepts)
        self.factor_probe = nn.Linear(hidden_dim, num_factors)
        self.num_concepts = num_concepts
        self.num_factors = num_factors
        self.top_k = top_k

    def forward(self, h):                            # h: [B, T, D]  (per-frame hidden state)
        concept_logits = self.concept_probe(h)          # [B, T, m]
        factor_logits = self.factor_probe(h)              # [B, T, f]
        all_logits = torch.cat([concept_logits, factor_logits], dim=-1)  # [B, T, m+f]

        k = min(self.top_k, all_logits.shape[-1])
        topk_vals, topk_idx = all_logits.abs().topk(k, dim=-1)
        gathered = torch.gather(all_logits, -1, topk_idx)
        sparse = torch.zeros_like(all_logits).scatter_(-1, topk_idx, gathered)

        concept_sparse = sparse[..., :self.num_concepts]
        factor_sparse = sparse[..., self.num_concepts:]
        return concept_sparse, factor_sparse, concept_logits, sparse


class ActionHead(nn.Module):
    """Consumes ONLY the sparse ILRM vector for the FINAL frame in the
    window -- never the raw backbone hidden state."""

    def __init__(self, sparse_dim, hidden=32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(sparse_dim, hidden), nn.ReLU())
        self.steering_head = nn.Linear(hidden, 1)
        self.brake_head = nn.Linear(hidden, 1)
        self.lane_change_head = nn.Linear(hidden, 3)  # {left, keep, right}

    def forward(self, sparse_vec_last):    # [B, sparse_dim]
        z = self.trunk(sparse_vec_last)
        steering = torch.tanh(self.steering_head(z)).squeeze(-1)
        brake = torch.sigmoid(self.brake_head(z)).squeeze(-1)
        lane_change_logits = self.lane_change_head(z)
        return steering, brake, lane_change_logits


class InterpretableVLA(nn.Module):
    def __init__(self, top_k=4, num_factors=4):
        super().__init__()
        self.backbone = VLABackbone()
        self.ilrm = ILRM(self.backbone.fused_dim, top_k=top_k, num_factors=num_factors)
        sparse_dim = NUM_CONCEPTS + num_factors
        self.action_head = ActionHead(sparse_dim)

    def forward(self, frames, lang_ids):
        h_seq, vis_grids, lang_seq, lang_emb = self.backbone(frames, lang_ids)
        concept_sparse, factor_sparse, concept_logits, sparse_full = self.ilrm(h_seq)
        sparse_last = torch.cat([concept_sparse[:, -1], factor_sparse[:, -1]], dim=-1)
        steering, brake, lane_change_logits = self.action_head(sparse_last)
        return {
            "steering": steering, "brake": brake, "lane_change_logits": lane_change_logits,
            "concept_sparse": concept_sparse, "factor_sparse": factor_sparse,
            "concept_logits": concept_logits, "sparse_full": sparse_full,
            "vis_grids": vis_grids, "lang_seq": lang_seq, "lang_emb": lang_emb,
            "h_seq": h_seq,
        }
