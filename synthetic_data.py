"""
synthetic_data.py
------------------
Rule-based synthetic driving-scene generator.

Real nuScenes / BDD100K / Talk2Car data cannot be downloaded in this
environment, so this module generates a small synthetic proxy dataset with
KNOWN ground-truth latent factors (lead-vehicle distance, pedestrian intent,
traffic-light state, lane curvature, language-goal match, occlusion risk).
Because the ground-truth factors are known by construction, we can both
supervise the concept bottleneck AND check afterwards whether it recovered
factors that actually match the generative variables -- this is the only way
to validate a concept bottleneck's correctness on data where we don't have
a large expert-labeled real dataset available.

Each example is a short temporal window of T synthetic camera frames
(rendered as simple tensors, not real images) plus one language instruction,
and the "expert" action trajectory over that window is computed by a
deterministic rule-based driving policy over the latent factors -- this
stands in for the expert demonstrations that would normally come from
logged human driving.
"""

import numpy as np
import torch

IMG_SIZE = 32          # synthetic camera frame is IMG_SIZE x IMG_SIZE, 3 channels
T_WINDOW = 10           # frames per example (temporal window)
VOCAB = ["<pad>", "stop", "go", "turn", "left", "right", "at", "the",
         "light", "for", "pedestrian", "yield", "to", "lead", "car",
         "follow", "lane", "keep", "in", "current", "change", "slow",
         "down", "proceed", "carefully", "ahead", "crossing", "clear"]
VOCAB2IDX = {w: i for i, w in enumerate(VOCAB)}
MAX_LANG_LEN = 8

CONCEPT_NAMES = [
    "lead_vehicle_distance",   # 0 = very close, 1 = far
    "pedestrian_intent",       # 0 = not crossing, 1 = crossing
    "traffic_light_state",     # 0 = red, 0.5 = yellow, 1 = green
    "lane_curvature",          # -1 = hard left, 0 = straight, 1 = hard right
    "language_goal_match",     # 0 = instruction contradicts safe action, 1 = matches
    "occlusion_risk",          # 0 = clear, 1 = heavily occluded
]
NUM_CONCEPTS = len(CONCEPT_NAMES)

INSTRUCTION_TEMPLATES = [
    (["stop", "at", "the", "light"], "stop_at_light"),
    (["go", "at", "the", "light"], "go_at_light"),
    (["yield", "to", "pedestrian", "crossing"], "yield_pedestrian"),
    (["follow", "lead", "car", "slow", "down"], "follow_lead"),
    (["turn", "left", "carefully"], "turn_left"),
    (["turn", "right", "carefully"], "turn_right"),
    (["keep", "in", "current", "lane"], "keep_lane"),
    (["proceed", "ahead", "clear"], "proceed"),
]


def encode_instruction(tokens):
    ids = [VOCAB2IDX[t] for t in tokens][:MAX_LANG_LEN]
    ids += [VOCAB2IDX["<pad>"]] * (MAX_LANG_LEN - len(ids))
    return ids


def render_frame(lead_dist, ped_intent, light_state, curvature, occlusion, t_frac, rng):
    """Render a very simple synthetic 'camera frame' as a 3xHxW tensor.
    Not a real image -- a structured tensor whose regions encode the scene
    factors, so spatial saliency (Section 4.2 of the report) has real
    per-region signal to recover instead of being purely decorative."""
    img = np.zeros((3, IMG_SIZE, IMG_SIZE), dtype=np.float32)

    # traffic light patch (top strip): red/yellow/green channel intensity
    tl_row = slice(0, 4)
    if light_state < 0.33:
        img[0, tl_row, :] = 0.9   # red channel
    elif light_state < 0.66:
        img[0, tl_row, :] = 0.6
        img[1, tl_row, :] = 0.6   # yellow-ish
    else:
        img[1, tl_row, :] = 0.9   # green channel

    # lead vehicle blob (center column): closer -> bigger, lower in frame
    size = int(2 + (1 - lead_dist) * 10)
    cy = IMG_SIZE - 6 - int((1 - lead_dist) * 8)
    cx = IMG_SIZE // 2
    y0, y1 = max(0, cy - size // 2), min(IMG_SIZE, cy + size // 2)
    x0, x1 = max(0, cx - size // 2), min(IMG_SIZE, cx + size // 2)
    img[2, y0:y1, x0:x1] += 0.7   # blue channel = lead vehicle

    # pedestrian blob (moves toward crossing as t_frac and ped_intent increase):
    if ped_intent > 0.3:
        px = int(4 + (IMG_SIZE - 8) * min(1.0, t_frac * ped_intent * 1.3))
        py = IMG_SIZE - 10
        img[1, py:py + 3, px:px + 3] += 0.8 * ped_intent  # green blob

    # lane curvature: diagonal stripe shifting with curvature
    for row in range(6, IMG_SIZE - 2):
        offset = int(curvature * (row - IMG_SIZE / 2) * 0.4)
        col = IMG_SIZE // 2 + offset
        if 0 <= col < IMG_SIZE:
            img[:, row, col] = np.clip(img[:, row, col] + 0.4, 0, 1)

    # occlusion: additive structured noise over the whole frame
    if occlusion > 0:
        noise = rng.normal(0, occlusion * 0.25, size=img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 1)

    return img


def expert_policy(lead_dist, ped_intent, light_state, curvature, lang_match, occlusion):
    """Deterministic rule-based 'expert' -- stands in for logged human driving.
    Returns (steering, brake, lane_change_logit_target) for the FINAL frame
    of the window, which is what the action head is trained to predict."""
    # Braking: hard if pedestrian crossing or red light or lead vehicle close
    brake = 0.0
    if ped_intent > 0.5:
        brake = max(brake, 0.9)
    if light_state < 0.33:
        brake = max(brake, 0.85)
    if lead_dist < 0.3:
        brake = max(brake, 0.7 * (0.3 - lead_dist) / 0.3 + 0.3)
    brake = float(np.clip(brake, 0, 1))

    # Steering: follows lane curvature, but straightened out under heavy braking
    steering = curvature * (1.0 - 0.5 * brake)
    steering = float(np.clip(steering, -1, 1))

    # Lane change: only attempted if language explicitly matches AND it's safe
    # (no pedestrian, not braking hard, light not red)
    lane_change = 0  # 0 = keep, 1 = right, -1 = left
    if lang_match > 0.5 and brake < 0.4 and ped_intent < 0.3:
        lane_change = 1 if curvature > 0.15 else (-1 if curvature < -0.15 else 0)

    return steering, brake, lane_change


def sample_example(rng):
    lead_dist = rng.uniform(0.05, 1.0)
    ped_intent = rng.choice([0.0, 0.0, 0.0, rng.uniform(0.4, 1.0)])  # mostly no pedestrian
    light_state = rng.choice([0.0, 0.5, 1.0])
    curvature = rng.uniform(-1, 1)
    occlusion = rng.choice([0.0, 0.0, rng.uniform(0.2, 0.6)])

    tokens, intent_name = INSTRUCTION_TEMPLATES[rng.integers(0, len(INSTRUCTION_TEMPLATES))]
    # language_goal_match: does the instruction's implied action agree with
    # what the rule-based expert would do anyway?
    implied_lane_change = intent_name in ("turn_left", "turn_right")
    curvature_sign_ok = (intent_name == "turn_left" and curvature < -0.1) or \
                        (intent_name == "turn_right" and curvature > 0.1)
    lang_match = 1.0 if (not implied_lane_change or curvature_sign_ok) else 0.15
    if intent_name == "stop_at_light" and light_state > 0.66:
        lang_match = min(lang_match, 0.2)  # instruction says stop but light is green
    if intent_name == "go_at_light" and light_state < 0.33:
        lang_match = min(lang_match, 0.2)

    frames = np.stack([
        render_frame(lead_dist, ped_intent, light_state, curvature, occlusion,
                     t_frac=(t + 1) / T_WINDOW, rng=rng)
        for t in range(T_WINDOW)
    ], axis=0)  # [T, 3, H, W]

    steering, brake, lane_change = expert_policy(
        lead_dist, ped_intent, light_state, curvature, lang_match, occlusion)

    concept_labels = np.array([lead_dist, ped_intent, light_state,
                                (curvature + 1) / 2, lang_match, occlusion],
                               dtype=np.float32)

    return {
        "frames": frames.astype(np.float32),
        "lang_ids": np.array(encode_instruction(tokens), dtype=np.int64),
        "lang_tokens": tokens,
        "concept_labels": concept_labels,
        "steering": np.float32(steering),
        "brake": np.float32(brake),
        "lane_change": np.int64(lane_change + 1),  # shift to {0,1,2} = {left,keep,right}
        "raw_factors": dict(lead_dist=lead_dist, ped_intent=ped_intent,
                             light_state=light_state, curvature=curvature,
                             lang_match=lang_match, occlusion=occlusion),
        "instruction_name": intent_name,
    }


class SyntheticDrivingDataset(torch.utils.data.Dataset):
    def __init__(self, n_examples, seed):
        rng = np.random.default_rng(seed)
        self.examples = [sample_example(rng) for _ in range(n_examples)]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "frames": torch.from_numpy(ex["frames"]),
            "lang_ids": torch.from_numpy(ex["lang_ids"]),
            "concept_labels": torch.from_numpy(ex["concept_labels"]),
            "steering": torch.tensor(ex["steering"]),
            "brake": torch.tensor(ex["brake"]),
            "lane_change": torch.tensor(ex["lane_change"]),
        }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ex = sample_example(rng)
    print("instruction:", ex["lang_tokens"], "->", ex["instruction_name"])
    print("frames shape:", ex["frames"].shape)
    print("concept labels:", dict(zip(CONCEPT_NAMES, ex["concept_labels"])))
    print("action: steering=%.2f brake=%.2f lane_change=%d" %
          (ex["steering"], ex["brake"], ex["lane_change"] - 1))
