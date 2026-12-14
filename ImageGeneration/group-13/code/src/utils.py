from __future__ import annotations
import json, os, random, time
import numpy as np
import torch
import cv2


def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def seed_all(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_tensor(bgr: np.ndarray, device="cuda") -> torch.Tensor:
    """BGR uint8 (H,W,3) -> (1,3,H,W) float32 in [-1,1]"""
    x = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).float() / 127.5 - 1.0
    return x.permute(2, 0, 1).unsqueeze(0).to(device)


def to_bgr(x: torch.Tensor) -> np.ndarray:
    """(1,3,H,W)/(3,H,W) in [-1,1] -> BGR uint8"""
    x = x.detach().float().cpu()
    if x.dim() == 4:
        x = x[0]
    x = ((x + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    return np.ascontiguousarray(x[:, :, ::-1])


def to_rgb(x) -> np.ndarray:
    """给 Gradio/可视化用: 返回 RGB"""
    b = to_bgr(x) if torch.is_tensor(x) else x
    return np.ascontiguousarray(b[:, :, ::-1])


def cos_np(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def tv_loss(x: torch.Tensor) -> torch.Tensor:
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return dh + dw


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2,
                  default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


def strip(images, labels=None, h=320, gap=8, pad=28) -> np.ndarray:
    """把若干 BGR 图横向拼成一张带标签的对比图"""
    outs = []
    for i, im in enumerate(images):
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        canvas = np.full((h + pad, im.shape[1], 3), 255, np.uint8)
        canvas[pad:, :, :] = im
        if labels:
            cv2.putText(canvas, str(labels[i]), (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 1, cv2.LINE_AA)
        outs.append(canvas)
        outs.append(np.full((h + pad, gap, 3), 255, np.uint8))
    return np.concatenate(outs[:-1], axis=1)


def grid(images, cols=4, cell=256, labels=None, gap=6) -> np.ndarray:
    """候选图网格"""
    rows = int(np.ceil(len(images) / cols))
    canvas = np.full((rows * (cell + 22) + gap, cols * (cell + gap) + gap, 3), 255, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        im = cv2.resize(im, (cell, cell))
        y, x = gap + r * (cell + 22), gap + c * (cell + gap)
        canvas[y:y + cell, x:x + cell] = im
        if labels:
            cv2.putText(canvas, str(labels[i])[:34], (x + 2, y + cell + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


class Timer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0
        print(f"[time] {self.name}: {self.dt:.2f}s")