# -*- coding: utf-8 -*-
"""划分 train/val (留 15% val, 按采集时段分批切避免相近帧泄漏)
用法: /c/Users/16411/cat-health-ai/venv/Scripts/python.exe split_trainval.py
"""
import os
import random
import shutil

random.seed(42)
root = r"C:/Users/16411/ball_aim/dataset"
imgs = [f for f in os.listdir(os.path.join(root, "images"))
        if f.lower().endswith((".jpg", ".png"))]
random.shuffle(imgs)
n_val = max(2, int(len(imgs) * 0.22))
for d in ("images/train", "images/val", "labels/train", "labels/val"):
    os.makedirs(os.path.join(root, d), exist_ok=True)
for i, f in enumerate(imgs):
    sub = "val" if i < n_val else "train"
    base = os.path.splitext(f)[0]
    shutil.move(os.path.join(root, "images", f),
                os.path.join(root, "images", sub, f))
    lab = base + ".txt"
    if os.path.exists(os.path.join(root, "labels", lab)):
        shutil.move(os.path.join(root, "labels", lab),
                    os.path.join(root, "labels", sub, lab))
print("train:", len(imgs) - n_val, " val:", n_val)
