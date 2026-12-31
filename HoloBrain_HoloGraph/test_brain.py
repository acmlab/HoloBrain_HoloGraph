"""
Test the model.pth saved by train_brain.py on the held-out fold in the current folder.

fold1/train holds the other 4 folds, fold1/test holds the held-out fold,
and fold1/test/model.pth links to ../train/model.pth.

HCP-YA (7 tasks):

    cd fold1/train
    CUDA_VISIBLE_DEVICES=0 python ../../train_brain.py --data HCP-YA --num_class 7 --L 2 --Q 8 --N 4 --h 256 --batchsize 64 --epochs 200 --lr 1e-3
    cd ../test
    CUDA_VISIBLE_DEVICES=0 python ../../test_brain.py --data HCP-YA --num_class 7 --L 2 --Q 8 --N 4 --h 256

"""
import argparse

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from source.data.create_dataset import create_dataset
from source.holograph_holobrain import HoloBrain
from train_brain import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="model.pth")
parser.add_argument("--data", type=str, default="HCP-YA")
parser.add_argument("--batchsize", type=int, default=256)
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--num_nodes", type=int, default=116)
parser.add_argument("--num_class", type=int, default=4)
parser.add_argument("--L", type=int, default=1)
parser.add_argument("--h", type=int, default=256)
parser.add_argument("--Q", type=int, default=8)
parser.add_argument("--N", type=int, default=4)
parser.add_argument("--gamma", type=float, default=1.0)


def main():
    args = parser.parse_args()
    accelerator = Accelerator()
    device = accelerator.device
    dataset = create_dataset(args.data)
    model = HoloBrain(n=args.N, ch=args.h, L=args.L, Q=args.Q, num_class=args.num_class,
                      feature_dim=dataset[0][0].shape[0], num_nodes=args.num_nodes, gamma=args.gamma,
                      homo=False, gst_total=4, dropout=0.5).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))

    test_loader = DataLoader(dataset, batch_size=args.batchsize, shuffle=False, num_workers=args.num_workers)
    (acc, pre, rec, f1), _, _, _ = evaluate(model, accelerator, test_loader, device, None)
    print(f"{len(dataset)} samples, Test Acc: {acc:.4f}, Precision: {pre:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")


if __name__ == "__main__":
    main()
