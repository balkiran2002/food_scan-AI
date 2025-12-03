# src/prepare_dataset.py
"""
Prepare dataset: create an 80/20 train/val split from folder-per-class dataset.
Usage:
    python src/prepare_dataset.py --data_dir ./data --out_dir ./work --seed 42
"""

import os
import random
import shutil
import argparse

def make_split(data_dir, out_dir, split_ratio=0.8, seed=42):
    train_dir = os.path.join(out_dir, "train")
    val_dir = os.path.join(out_dir, "val")

    if os.path.exists(train_dir) and os.path.exists(val_dir):
        print("Train/val already exist at", out_dir)
        return

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    random.seed(seed)
    for cls in classes:
        src_dir = os.path.join(data_dir, cls)
        imgs = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(imgs)
        split = int(len(imgs) * split_ratio)
        train_imgs = imgs[:split]
        val_imgs = imgs[split:]

        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

        for f in train_imgs:
            shutil.copy(os.path.join(src_dir, f), os.path.join(train_dir, cls, f))
        for f in val_imgs:
            shutil.copy(os.path.join(src_dir, f), os.path.join(val_dir, cls, f))
    print("Created train/val with classes:", classes)
    print("Train dir:", train_dir)
    print("Val dir:  ", val_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to original dataset (folder-per-class)")
    parser.add_argument("--out_dir", type=str, default="./work", help="Output folder for train/val")
    parser.add_argument("--split", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_split(args.data_dir, args.out_dir, split_ratio=args.split, seed=args.seed)
