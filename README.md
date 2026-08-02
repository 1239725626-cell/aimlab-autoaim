# Aim Lab 自动瞄准（YOLOv8 自训模型）

单机游戏 / 学习研究用：用自定义训练的 YOLOv8 实时识别 Aim Lab 靶球，自动把准星吸到球上并自动开火。

## 效果

- 屏幕采集 → 自定义 YOLO 识别靶球（`best.pt`，mAP50 ≈ 0.99）
- 自动瞄准：自适应灵敏度的 SendInput 相对移动控制，把球吸到屏幕中心
- 自动开火：准星对准球心后自动点左键
- 调试窗口：实时显示检测框和瞄准点

## 文件说明

| 文件 | 作用 |
|------|------|
| `autoaim_ball.py` | 主程序（采集 → 检测 → 瞄准 → 开火） |
| `best.pt` | 训练好的靶球检测模型（唯一类别 class 0: ball） |
| `start_autoaim.bat` | 双击启动（Windows） |
| `capture_dataset.py` | 采集 Aim Lab 训练截图 |
| `auto_label.py` | 颜色分割自动生成 YOLO 标签（引导标注） |
| `make_synthetic.py` | 合成数据扩充（解决小样本过拟合） |
| `train_model.py` | 训练脚本（yolov8n 迁移学习） |
| `test_detection.py` | 离线检测测试 |
| `split_trainval.py` | 划分训练/验证集 |

## 环境

```
pip install ultralytics mss opencv-python numpy torch
```

Python 3.11 + CUDA GPU（RTX 4060 实测 20~40 FPS）。

## 使用

```bash
# 直接跑主程序
python autoaim_ball.py
# 或双击 start_autoaim.bat
```

- **F2** = 开关自动瞄准
- **F5** = 显示/隐藏调试窗口
- **Ctrl+C** = 退出

游戏需设为**无边框窗口铺满屏幕**（独占全屏截图不到），并在管理员权限下运行效果最佳。

## 重新训练（可选）

如果你要识别别的目标：

1. `python capture_dataset.py` 打游戏采截图
2. `python auto_label.py` 生成标签 → 用 labelImg 人工复核
3. `python make_synthetic.py` 合成扩充
4. `python train_model.py` 训练
5. 把 `runs/aimlab/weights/best.pt` 复制为 `best.pt`，改 `autoaim_ball.py` 的 `TARGET_CLASS`

## 说明

仅用于单机游戏 / 学习研究。多人在线对局中使用外挂违反公平性，请勿用于联网竞技。
