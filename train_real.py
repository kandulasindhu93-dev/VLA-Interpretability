"""Train on the downloaded Kaggle Indian-roads dataset."""
import argparse
from train import train_indian_roads

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/real_driving/indian_dataset")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--max-samples", type=int, default=6000)
args = parser.parse_args()
train_indian_roads(args.root, args.epochs, args.batch_size, args.max_samples)
