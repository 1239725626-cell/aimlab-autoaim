# -*- coding: utf-8 -*-
"""
auto_label.py — 颜色分割批量生成 YOLO 标签(class 0: ball)
原则: 高精度、可漏不可错。只自动标"明显是圆球"的目标,
漏掉的(低饱和白/灰/紫球、贴边球、条纹被拆成两块的)由人工在 labelImg 补。
用法:
  /c/Users/16411/cat-health-ai/venv/Scripts/python.exe auto_label.py \
      --src C:/Users/16411/ball_aim/dataset/images \
      --out C:/Users/16411/ball_aim/dataset/labels --preview 1
输出: 每张图同名 .txt, 每行 "0 cx cy w h"(全部归一化)。
"""
import argparse
import os

import cv2
import numpy as np

CIRC_THR = 0.50
REF_W, REF_H = 2800, 1840  # 参考分辨率, 面积范围按比例缩放


def circularity(c):
    a = cv2.contourArea(c)
    p = cv2.arcLength(c, True)
    return 0.0 if p == 0 else 4 * np.pi * a / (p * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"C:/Users/16411/ball_aim/dataset/images")
    ap.add_argument("--out", default=r"C:/Users/16411/ball_aim/dataset/labels")
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in os.listdir(args.src)
                   if f.lower().endswith((".jpg", ".png")))
    if not files:
        print("images/ 为空, 先跑 capture_dataset.py")
        return
    for fn in files:
        img = cv2.imread(os.path.join(args.src, fn))
        if img is None:
            continue
        H, W = img.shape[:2]
        scale = (W * H) / (REF_W * REF_H)
        min_area, max_area = 2500 * scale, 90000 * scale
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        # 高饱和全覆盖色带: 红橙黄绿青蓝紫都算; 白/灰/黑球(S低)会漏 -> 人工补
        m = (((s > 60) & (v > 60)) * 255).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # 并条纹球
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        vis = img.copy()
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_area or a > max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:  # 贴边不标
                continue
            if circularity(c) < CIRC_THR:
                continue
            cx = min(max((x + w / 2) / W, 0.001), 0.999)
            cy = min(max((y + h / 2) / H, 0.001), 0.999)
            bw = min(max(w / W, 0.001), 0.999)
            bh = min(max(h / H, 0.001), 0.999)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        base = os.path.splitext(fn)[0]
        with open(os.path.join(args.out, base + ".txt"), "w") as f:
            f.write("\n".join(lines))
        print(f"{fn}: {len(lines)} 个自动框")
        if args.preview:
            cv2.imwrite(os.path.join(args.src, base + "_preview.jpg"), vis)
    print("完成。已知可能误报位置: 左上角 Aim Lab logo、右上角黄色计分图标、右下角 HUD 面板")


if __name__ == "__main__":
    main()
