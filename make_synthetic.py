# -*- coding: utf-8 -*-
"""合成数据扩充 + 组装 train_all / val_all
从真实图抠球精灵, 随机粘贴生成合成训练图; 真实验证图保持不动作 val。"""
import os
import random

import cv2
import numpy as np

random.seed(42)

REAL_DIRS = [
    (r"C:/Users/16411/ball_aim/dataset/images/train", r"C:/Users/16411/ball_aim/dataset/labels/train"),
    (r"C:/Users/16411/ball_aim/dataset/images/val",   r"C:/Users/16411/ball_aim/dataset/labels/val"),
]
OUT_TRAIN_IMG = r"C:/Users/16411/ball_aim/dataset/train_all/images"
OUT_TRAIN_LAB = r"C:/Users/16411/ball_aim/dataset/train_all/labels"
OUT_VAL_IMG   = r"C:/Users/16411/ball_aim/dataset/val_all/images"
OUT_VAL_LAB   = r"C:/Users/16411/ball_aim/dataset/val_all/labels"
VARIANTS_PER_IMG = 20          # 每张真实训练图生成 20 张合成图
NEW_BALLS_RANGE = (3, 7)       # 每张粘贴 3~7 个新球
MIN_DIST_PX = 90               # 新球与已有球中心最小像素距离

for d in (OUT_TRAIN_IMG, OUT_TRAIN_LAB, OUT_VAL_IMG, OUT_VAL_LAB):
    os.makedirs(d, exist_ok=True)


def load_labels(labdir, name):
    path = os.path.join(labdir, name + ".txt")
    boxes = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            v = line.split()
            if len(v) >= 5:
                boxes.append(tuple(map(float, v[1:5])))
    return boxes


def write_yolo(labpath, labels):
    with open(labpath, "w", encoding="utf-8") as f:
        for (cx, cy, w, h) in labels:
            f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


# 收集真实图 + 球精灵
real_images = []   # (img, labels, is_train, name)
sprites = []
for imgdir, labdir in REAL_DIRS:
    for fn in sorted(os.listdir(imgdir)):
        if not fn.lower().endswith((".png", ".jpg")):
            continue
        name = os.path.splitext(fn)[0]
        img = cv2.imread(os.path.join(imgdir, fn))
        if img is None:
            continue
        labels = load_labels(labdir, name)
        is_train = "train" in imgdir
        real_images.append((img, labels, is_train, name))
        H, W = img.shape[:2]
        for (cx, cy, w, h) in labels:
            x1 = int((cx - w / 2) * W); y1 = int((cy - h / 2) * H)
            x2 = int((cx + w / 2) * W); y2 = int((cy + h / 2) * H)
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, W), min(y2, H)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = img[y1:y2, x1:x2].copy()
            ch, cw = crop.shape[:2]
            mask = np.zeros((ch, cw), np.uint8)
            cv2.circle(mask, (cw // 2, ch // 2), min(cw, ch) // 2 - 1, 255, -1)
            sprites.append((crop, mask))
print(f"球精灵: {len(sprites)}")

# 真实训练图 -> train_all
seq = 0
for img, labels, is_train, name in real_images:
    if is_train:
        fn = f"real_{seq:04d}.png"
        cv2.imwrite(os.path.join(OUT_TRAIN_IMG, fn), img)
        write_yolo(os.path.join(OUT_TRAIN_LAB, fn[:-4] + ".txt"), labels)
        seq += 1

# 合成训练图(只用真实训练图做背景, 保持 val 干净)
for img, labels, is_train, name in real_images:
    if not is_train:
        continue
    H, W = img.shape[:2]
    for _ in range(VARIANTS_PER_IMG):
        out = img.copy()
        new_labels = list(labels)
        existing = [(c[0] * W, c[1] * H) for c in new_labels]
        new = random.randint(*NEW_BALLS_RANGE)
        attempts = 0
        while new > 0 and attempts < 60:
            attempts += 1
            sp, sm = random.choice(sprites)
            sh, sw = sp.shape[:2]
            scale = random.uniform(0.6, 1.6)
            tw, th = max(int(sw * scale), 8), max(int(sh * scale), 8)
            x = random.randint(0, W - tw - 1)
            y = random.randint(0, H - th - 1)
            cx, cy = x + tw / 2, y + th / 2
            if any(((cx - ex) ** 2 + (cy - ey) ** 2) < MIN_DIST_PX ** 2
                   for (ex, ey) in existing):
                continue
            sp2 = cv2.resize(sp, (tw, th))
            sm2 = cv2.resize(sm, (tw, th))
            if random.random() < 0.5:
                sp2 = np.clip(sp2 * random.uniform(0.85, 1.15), 0, 255).astype(np.uint8)
            roi = out[y:y + th, x:x + tw]
            m3 = (sm2[:, :, None] > 0).astype(np.float32)
            out[y:y + th, x:x + tw] = (roi * (1 - m3) + sp2 * m3).astype(np.uint8)
            new_labels.append((cx / W, cy / H, tw / W, th / H))
            existing.append((cx, cy))
            new -= 1
        fn = f"syn_{seq:04d}.png"
        cv2.imwrite(os.path.join(OUT_TRAIN_IMG, fn), out)
        write_yolo(os.path.join(OUT_TRAIN_LAB, fn[:-4] + ".txt"), new_labels)
        seq += 1

# 真实验证图 -> val_all (原样保留, 不加合成)
seqv = 0
for img, labels, is_train, name in real_images:
    if not is_train:
        fn = f"val_{seqv:04d}.png"
        cv2.imwrite(os.path.join(OUT_VAL_IMG, fn), img)
        write_yolo(os.path.join(OUT_VAL_LAB, fn[:-4] + ".txt"), labels)
        seqv += 1

n_tr = len([f for f in os.listdir(OUT_TRAIN_IMG) if f.endswith(".png")])
n_va = len([f for f in os.listdir(OUT_VAL_IMG) if f.endswith(".png")])
print(f"训练集: {n_tr} 张  验证集: {n_va} 张  -> train_all / val_all")
