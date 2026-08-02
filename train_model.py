# -*- coding: utf-8 -*-
"""训练自定义 Aim Lab 靶球检测模型 (yolov8n, 迁移学习)"""
from ultralytics import YOLO

if __name__ == "__main__":
    m = YOLO(r"C:/Users/16411/cat-health-ai/models/yolov8n.pt")
    m.train(
        data=r"C:/Users/16411/ball_aim/dataset/data.yaml",
        imgsz=640,
        epochs=150,
        batch=8,
        patience=40,
        device=0,
        project=r"C:/Users/16411/ball_aim/runs",
        name="aimlab",
        plots=True,
    )
