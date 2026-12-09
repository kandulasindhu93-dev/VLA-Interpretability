"""Run the research model on a local video and language command.

Example: python infer_video.py --video clip.mp4 --instruction "Turn right at the next street"
This is a research inference demo, not a road-ready controller.
"""
import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image

from data.transforms import image_to_tensor
from model import InterpretableVLA
from synthetic_data import CONCEPT_NAMES, MAX_LANG_LEN, VOCAB2IDX


def read_video(path: Path, length: int = 9) -> torch.Tensor:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indexes = torch.linspace(0, max(total - 1, 0), length).round().long().tolist() if total else list(range(length))
    wanted = set(indexes)
    index = 0
    while len(frames) < length:
        ok, frame = cap.read()
        if not ok:
            break
        if index in wanted:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        index += 1
    cap.release()
    if not frames:
        raise ValueError("Video contains no readable frames")
    while len(frames) < length:
        frames.insert(0, frames[0].copy())
    return torch.stack([image_to_tensor(frame) for frame in frames[-length:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ilrm_vla.pt"))
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Train explicitly first with python train.py")
    words = [w.lower().strip(".,!?;:") for w in args.instruction.split()]
    tokens = [w for w in words if w in VOCAB2IDX][:MAX_LANG_LEN] or ["proceed", "ahead", "clear"]
    ids = [VOCAB2IDX[t] for t in tokens] + [VOCAB2IDX["<pad>"]] * (MAX_LANG_LEN - len(tokens))
    model = InterpretableVLA()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    clip = read_video(args.video)
    with torch.no_grad():
        out = model(clip.unsqueeze(0), torch.tensor(ids).unsqueeze(0))
    steering = float(out["steering"].item())
    brake = float(out["brake"].item())
    lane = ["left", "keep", "right"][int(out["lane_change_logits"].argmax(-1).item())]
    active = out["sparse_full"][0, -1].abs().nonzero().flatten().tolist()
    names = list(CONCEPT_NAMES)
    evidence = [names[i] if i < len(names) else f"factor_{i-len(names)+1}" for i in active]
    print(f"Instruction: {args.instruction}\nSteering: {steering:.3f} (-1 left, +1 right)\nBrake: {brake:.3f}\nLane change: {lane}\nActive latent evidence: {', '.join(evidence) or 'none'}")
    print("Research model output; checkpoint training domain determines validity. Not a real-world driving recommendation.")


if __name__ == "__main__":
    main()
