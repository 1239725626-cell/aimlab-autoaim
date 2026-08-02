# -*- coding: utf-8 -*-
"""
YOLOv8 小球自动瞄准（单机游戏 / 学习研究用）

用法:
    python autoaim_ball.py
默认按 Q 键 开关自动瞄准，Ctrl+C 退出。

依赖(除已装好的 ultralytics 外):
    pip install mss opencv-python
"""

import ctypes
import threading
import time

import cv2
import mss
import numpy as np
import torch
from ultralytics import YOLO

# ---- DPI 补偿: 保证截图坐标和鼠标坐标在同一个坐标系 ----
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

# ---------------- 配置区 ----------------
MODEL_PATH   = r"C:\Users\16411\ball_aim\best.pt"  # 自训 Aim Lab 靶球模型
TARGET_CLASS = 0             # 自训模型唯一类别: ball
CONF         = 0.60          # 置信度阈值(滤掉 logo/HUD 误报, 真球通常 0.9+)
IMGSZ        = 640           # 推理尺寸(与训练一致, 认小球必须 640)
SHOW_DEBUG   = True          # 调试用: 弹出窗口显示检测结果
DEBUG_SIZE   = (640, 360)    # 调试窗口大小(小窗口, 避免挡住整个屏幕)
DEBUG_KEY    = 0x74          # F5: 随时显示/隐藏调试窗口(不停止瞄准)

SMOOTHING    = 0.40          # 期望闭环增益(0.3~0.6稳定, 越大越快; 程序已自适应灵敏度)
DEAD_ZONE    = 8             # 死区: 球心离屏幕中心小于它就算命中
MAX_MOVE     = 400           # 单次注入最大移动量
AUTO_FIRE    = True          # 准星对准球心后自动开火
FIRE_COOLDOWN = 0.3          # 两次自动开火最小间隔(秒)
AIM_UP_RATIO = 0.20          # 瞄准点比球框中心上抬20%球高(抵消影子, 中心命中)
AIM_OFFSET   = (0, 0)        # 额外固定偏移(手动微调用)

FULLSCREEN   = True          # True=全屏采集; False=只采集屏幕中央一块(更快)
CENTER_W, CENTER_H = 960, 540

TOGGLE_KEY   = 0x71          # F2 键(VK_CODE), 开关自动瞄准(避免和游戏按键冲突)
# ----------------------------------------

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"[INFO] 推理设备: {DEVICE}")

with mss.mss() as sct:
    mon = sct.monitors[1]
    SW, SH = mon["width"], mon["height"]

if FULLSCREEN:
    REGION = {"left": 0, "top": 0, "width": SW, "height": SH}
else:
    REGION = {"left": (SW - CENTER_W) // 2, "top": (SH - CENTER_H) // 2,
              "width": CENTER_W, "height": CENTER_H}

model = YOLO(MODEL_PATH)
model.to(DEVICE)

# ---- GPU 加速: FP16 半精度推理 ----
fp16 = False
if str(DEVICE).startswith("cuda") or DEVICE == 0:
    try:
        model.half()
        fp16 = True
        print(f"[INFO] FP16: 开 (GPU: {torch.cuda.get_device_name(0)})")
    except Exception:
        print("[INFO] FP16: 不可用, 退回 FP32")
else:
    print("[INFO] 设备为 CPU")

# 预热: 先跑一次, 加载 CUDA 内核, 避免前几帧卡顿
model.predict(np.zeros((64, 64, 3), dtype=np.uint8), imgsz=IMGSZ,
              device=DEVICE, verbose=False, half=fp16)

# 跨线程共享状态
state = {"enabled": True, "target": None, "show_debug": True}
lock = threading.Lock()
stop_event = threading.Event()
new_target = threading.Event()   # 检测线程每帧通知瞄准线程注入一次


# ---- SendInput 相对鼠标移动(Aim Lab 用 raw input, SetCursorPos 无效) ----
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("u", _INPUTUNION)]


def send_mouse_move(dx, dy):
    """注入相对鼠标移动量, 游戏准星跟随 raw input; 返回 SendInput 结果(0=失败)"""
    if dx == 0 and dy == 0:
        return 0
    inp = _INPUT()
    inp.type = 0  # INPUT_MOUSE
    inp.u.mi.dx = int(dx)
    inp.u.mi.dy = int(dy)
    inp.u.mi.mouseData = 0
    inp.u.mi.dwFlags = MOUSEEVENTF_MOVE
    inp.u.mi.time = 0
    inp.u.mi.dwExtraInfo = None
    return ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def send_left_click():
    """注入一次左键点击(自动开火)"""
    def _click(flag):
        inp = _INPUT()
        inp.type = 0
        inp.u.mi.dx = 0
        inp.u.mi.dy = 0
        inp.u.mi.mouseData = 0
        inp.u.mi.dwFlags = flag
        inp.u.mi.time = 0
        inp.u.mi.dwExtraInfo = None
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    _click(MOUSEEVENTF_LEFTDOWN)
    _click(MOUSEEVENTF_LEFTUP)


def make_debug_topmost():
    """让 debug 窗口置顶 + 点击不抢焦点(切回游戏不沉底, 点它游戏不暂停)"""
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, "debug")
        if hwnd:
            ctypes.windll.user32.SetWindowPos(
                hwnd, -1, 0, 0, 0, 0,
                0x0001 | 0x0002 | 0x0010)  # HWND_TOPMOST + NOSIZE|NOMOVE|NOACTIVATE
            ex = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, -20, ex | 0x08000000 | 0x00000080)  # WS_EX_NOACTIVATE|TOOLWINDOW
    except Exception:
        pass


def detection_loop():
    """线程1: 采集 + YOLO 检测, 把球心的屏幕坐标写入共享状态"""
    dbg_created = False
    with mss.mss() as sct:
        frame_idx = 0
        while not stop_event.is_set():
            t0 = time.time()
            with lock:
                show_debug = state["show_debug"]
            # 按需创建/销毁调试窗口(F5 切换)
            if show_debug and not dbg_created:
                cv2.namedWindow("debug", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("debug", *DEBUG_SIZE)
                cv2.moveWindow("debug", max(SW - DEBUG_SIZE[0] - 10, 0), 10)  # 右上角
                dbg_created = True
            elif not show_debug and dbg_created:
                try:
                    cv2.destroyWindow("debug")
                except Exception:
                    pass
                dbg_created = False

            frame = np.array(sct.grab(REGION))          # BGRA
            img = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # 把 debug 窗口自身区域涂黑, 避免"套娃"回录自己
            if show_debug:
                try:
                    dx, dy, dw, dh = cv2.getWindowImageRect("debug")
                    x0 = dx - REGION["left"]
                    y0 = dy - REGION["top"]
                    x1 = min(x0 + dw, REGION["width"])
                    y1 = min(y0 + dh, REGION["height"])
                    x0, y0 = max(x0, 0), max(y0, 0)
                    if x1 > x0 and y1 > y0:
                        img[y0:y1, x0:x1] = 0
                except Exception:
                    pass

            results = model.predict(img, conf=CONF, imgsz=IMGSZ,
                                    device=DEVICE, verbose=False)
            best = None                                  # 离屏幕中心最近的球
            boxes = results[0].boxes
            if boxes is not None and len(boxes):
                cls = boxes.cls.cpu().numpy()
                xyxy = boxes.xyxy.cpu().numpy()
                cx0 = REGION["left"] + REGION["width"] / 2
                cy0 = REGION["top"] + REGION["height"] / 2
                best_d2 = None
                for c, b in zip(cls, xyxy):
                    if int(c) == TARGET_CLASS:
                        bx = (b[0] + b[2]) / 2 + REGION["left"]
                        by = (b[1] + b[3]) / 2 + REGION["top"]
                        d2 = (bx - cx0) ** 2 + (by - cy0) ** 2
                        if best_d2 is None or d2 < best_d2:
                            best_d2 = d2
                            best = b

            target = None
            if best is not None:
                bh = best[3] - best[1]
                cx = (best[0] + best[2]) / 2 + REGION["left"]
                cy = (best[1] + best[3]) / 2 + REGION["top"] - AIM_UP_RATIO * bh
                target = (cx, cy)

            with lock:
                state["target"] = target
            new_target.set()   # 通知瞄准线程: 这一帧已更新

            if show_debug and dbg_created:
                if best is not None:
                    cv2.rectangle(img, (int(best[0]), int(best[1])),
                                  (int(best[2]), int(best[3])), (0, 255, 0), 2)
                    # 红色十字 = 瞄准点(球心)
                    cx = int((best[0] + best[2]) / 2)
                    cy = int((best[1] + best[3]) / 2)
                    cv2.line(img, (cx - 10, cy), (cx + 10, cy), (0, 0, 255), 2)
                    cv2.line(img, (cx, cy - 10), (cx, cy + 10), (0, 0, 255), 2)
                cv2.imshow("debug", img)
                cv2.waitKey(1)
                if frame_idx % 300 == 0:   # 定期确保置顶/不抢焦点
                    make_debug_topmost()

            frame_idx += 1
            if frame_idx % 15 == 0:                       # 节流打印
                fps = 1 / max(time.time() - t0, 1e-6)
                with lock:
                    en = "ON" if state["enabled"] else "OFF"
                print(f"[检测] FPS:{fps:5.1f}  目标:{'有' if target else '无'}  开关:{en}")


def aim_loop():
    """线程2: 自适应灵敏度瞄准控制
    观察"注入多少 mickey -> 目标在屏幕移动多少像素"来估计游戏灵敏度(px/mickey),
    再把像素误差换算成 mickey 注入, 使收敛速度不随游戏灵敏度变化(不抖不慢)。"""
    ppm_x = 1.0                # 估计的游戏灵敏度: 每 mickey 移动多少像素
    ppm_y = 1.0
    prev_err = None
    last_inj = (0, 0)
    centered = 0
    last_fire = 0.0
    aim_n = 0

    while not stop_event.is_set():
        new_target.wait(1.0)      # 等检测线程出一帧
        new_target.clear()
        try:
            with lock:
                target = state["target"]
                enabled = state["enabled"]
            if not (enabled and target is not None):
                continue
            tx = target[0] + AIM_OFFSET[0]
            ty = target[1] + AIM_OFFSET[1]
            dx = tx - SW / 2      # 球心相对屏幕中心的误差(准星在屏幕中心)
            dy = ty - SH / 2
            dist2 = dx * dx + dy * dy

            if dist2 <= DEAD_ZONE * DEAD_ZONE:
                # 已对准 -> 自动开火
                centered += 1
                if AUTO_FIRE and centered >= 3 and time.time() - last_fire > FIRE_COOLDOWN:
                    send_left_click()
                    last_fire = time.time()
                    print("[开火] 命中!", flush=True)
                prev_err = (dx, dy)
                last_inj = (0, 0)
                continue
            centered = 0

            # 灵敏度估计: 上一帧注入后, 目标在屏幕上的位移 / 注入量
            if prev_err is not None:
                mvx = dx - prev_err[0]
                mvy = dy - prev_err[1]
                ijx, ijy = last_inj
                if abs(ijx) > 1 and abs(mvx) > 1.0:
                    inst = abs(mvx) / abs(ijx)
                    if 0.05 < inst < 50:
                        ppm_x = 0.92 * ppm_x + 0.08 * inst
                if abs(ijy) > 1 and abs(mvy) > 1.0:
                    inst = abs(mvy) / abs(ijy)
                    if 0.05 < inst < 50:
                        ppm_y = 0.92 * ppm_y + 0.08 * inst

            # 像素误差 -> mickey: 注入 = 误差/灵敏度 * 增益
            mx = int(round((dx / max(ppm_x, 0.05)) * SMOOTHING))
            my = int(round((dy / max(ppm_y, 0.05)) * SMOOTHING))
            # 接近死区但没到: 至少微移 1 mickey, 避免卡在死区外
            if mx == 0 and dx != 0:
                mx = 1 if dx > 0 else -1
            if my == 0 and dy != 0:
                my = 1 if dy > 0 else -1
            mx = max(-MAX_MOVE, min(MAX_MOVE, mx))
            my = max(-MAX_MOVE, min(MAX_MOVE, my))

            ret = send_mouse_move(mx, my)
            last_inj = (mx, my)
            prev_err = (dx, dy)
            aim_n += 1
            if aim_n % 120 == 0:
                print(f"[瞄准] 灵敏度≈{ppm_x:.2f}/{ppm_y:.2f}px 误差=({dx:.0f},{dy:.0f}) 注入=({mx},{my}) ret={ret}", flush=True)
        except Exception as e:
            print(f"[瞄准] 异常: {e}", flush=True)


def hotkey_loop():
    """线程3: Q 切换瞄准开关, F5 显示/隐藏调试窗口"""
    prev = False
    prev_dbg = False
    while not stop_event.is_set():
        cur = bool(ctypes.windll.user32.GetAsyncKeyState(TOGGLE_KEY) & 0x8000)
        if cur and not prev:
            with lock:
                state["enabled"] = not state["enabled"]
            with lock:
                en = "ON" if state["enabled"] else "OFF"
            print(f"\n[开关] 自动瞄准: {en}")
        prev = cur

        dcur = bool(ctypes.windll.user32.GetAsyncKeyState(DEBUG_KEY) & 0x8000)
        if dcur and not prev_dbg:
            with lock:
                state["show_debug"] = not state["show_debug"]
            with lock:
                sd = "显示" if state["show_debug"] else "隐藏"
            print(f"\n[调试窗口] {sd}")
        prev_dbg = dcur
        time.sleep(0.05)


if __name__ == "__main__":
    print(f"[INFO] 采集区域: {REGION}")
    print("[INFO] 按 F2 开关自动瞄准, F5 切换调试窗口, Ctrl+C 退出")

    for fn in (detection_loop, aim_loop, hotkey_loop):
        threading.Thread(target=fn, daemon=True).start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[退出] 再见")
    finally:
        stop_event.set()
        cv2.destroyAllWindows()
