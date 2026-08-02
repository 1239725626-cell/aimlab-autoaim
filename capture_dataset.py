# -*- coding: utf-8 -*-
"""
capture_dataset.py — 采集 Aim Lab 训练截图 -> dataset/images/
用法(用 ultralytics venv 跑):
  /c/Users/16411/cat-health-ai/venv/Scripts/python.exe capture_dataset.py --interval 2.0
  或只手动: /c/Users/16411/cat-health-ai/venv/Scripts/python.exe capture_dataset.py --interval 0

触发方式:
  - 间隔采集: 每 --interval 秒自动存一张(默认 2.5s, 匹配 Aim Lab 靶球刷新节奏)
  - 按键采集: 按 F9 手动截图(推荐, 换场景/换靶球颜色时按下)
  Ctrl+C 退出。文件编号从 images/ 里已有图片往后排, 不会覆盖旧图。
建议: 采集时关掉 HUD/记分板; 多开几局换图换颜色; 保持与自动瞄准相同的分辨率/DPI 模式。
"""
import argparse
import ctypes
import os
import time

import cv2
import mss
import numpy as np

SCREENSHOT_KEY = 0x78  # VK F9


def key_pressed(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aim Lab 训练截图采集")
    ap.add_argument("--interval", type=float, default=2.5,
                    help="间隔秒数, 0=只用 F9 手动")
    ap.add_argument("--out", default=r"C:/Users/16411/ball_aim/dataset/images")
    ap.add_argument("--min-diff", type=float, default=0.02,
                    help="与上一帧像素差异低于此比例则跳过(去重)")
    args = ap.parse_args()

    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
    os.makedirs(args.out, exist_ok=True)

    with mss.mss() as sct:
        mon = sct.monitors[1]
        region = {"left": 0, "top": 0,
                  "width": mon["width"], "height": mon["height"]}

        seq = len([f for f in os.listdir(args.out)
                   if f.lower().endswith((".jpg", ".png"))])
        prev_gray = None
        last_interval = time.time()
        last_key = False

        print(f"[采集] 区域 {region['width']}x{region['height']} -> {args.out}")
        print("[采集] F9=手动截图, 间隔自动截图, Ctrl+C 退出")

        while True:
            t0 = time.time()
            img = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)

            # 去重: 画面几乎没变就跳过, 避免同一构图存几十张
            skip = False
            if args.min_diff > 0:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and gray.shape == prev_gray.shape:
                    changed = float((cv2.absdiff(gray, prev_gray) > 8).mean())
                    if changed < args.min_diff:
                        skip = True
                prev_gray = gray

            now = time.time()
            trig_interval = args.interval > 0 and now - last_interval >= args.interval
            if trig_interval:
                last_interval = now
            key = key_pressed(SCREENSHOT_KEY)
            trig_key = key and not last_key
            last_key = key

            if (trig_interval or trig_key) and not skip:
                path = os.path.join(args.out, f"aimlab_{seq:04d}.jpg")
                cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                print(f"[采集] 保存 {path}  seq={seq}", flush=True)
                seq += 1

            time.sleep(max(0.0, 0.05 - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[退出] 采集结束")
