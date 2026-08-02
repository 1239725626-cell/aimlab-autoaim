# -*- coding: utf-8 -*-
"""离线检测测试: 直接对截图跑 YOLO, 看默认模型能不能认出 Aim Lab 靶球"""
import sys

import cv2
import torch
from ultralytics import YOLO

IMG = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\16411\Desktop\微信图片_20260802102949_19_20.jpg"
MODEL = r"C:\Users\16411\ball_aim\best.pt"
OUT = r"C:\Users\16411\ball_aim\test_result.jpg"
IMGSZ = int(sys.argv[2]) if len(sys.argv) > 2 else 640
CONF = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25

device = 0 if torch.cuda.is_available() else "cpu"
print(f"[设备] {device}  imgsz={IMGSZ}  conf={CONF}")
model = YOLO(MODEL).to(device)
try:
    model.half()
    half = True
    print("[FP16] on")
except Exception:
    half = False
    print("[FP16] off")

img = cv2.imread(IMG)
if img is None:
    print("读取图片失败:", IMG)
    sys.exit(1)
print(f"[图片] {img.shape[1]}x{img.shape[0]}")

results = model.predict(img, conf=CONF, imgsz=IMGSZ, device=device, half=half, verbose=False)
r = results[0]
names = r.names
boxes = r.boxes
if boxes is None or len(boxes) == 0:
    print(">>> 无任何检测结果 <<<")
else:
    print(f">>> 检测到 {len(boxes)} 个目标 <<<")
    for c, conf, xyxy in zip(boxes.cls, boxes.conf, boxes.xyxy):
        print(f"  {names[int(c)]:<12} conf={float(conf):.2f} "
              f"box=[{int(xyxy[0])},{int(xyxy[1])},{int(xyxy[2])},{int(xyxy[3])}]")

annotated = results[0].plot()
cv2.imwrite(OUT, annotated)
print("标注图已保存:", OUT)
