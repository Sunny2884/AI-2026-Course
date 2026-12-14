# NEW v2 — scripts/train_g.py
"""微调生成器 G（LoRA）。E / FaceNet / LPIPS 冻结，只训练 G 的适配器。

与 v1 的区别（针对老师要求与首次训练）:
  1) 与推理一致的轨迹: 从 init_from 对应的 t 开始，反向传播 rollout 步 DDIM，
     而不是随机单步；训练/推理都用 init_from。
  2) E 支持人脸中心裁剪 + 均值中心化（去掉“都是人脸”的公共常数项）。
  3) 有验证集: 每 val_every 步在 val 上生成并算 id/nonid/LPIPS/SSIM，保存 best。
  4) 梯度累积、日志目录自动创建、可恢复、保存 e_mean 与训练元数据。

用法:
  python scripts\\train_g.py --pair_dirs data\\dataset_small\\train ^
      --val_dirs data\\dataset_small\\val --steps 200 --size 384 ^
      --init_from 0.35 --rollout 3 --gen_steps 30 ^
      --out models\\lora_g.pt --log logs\\train_g.txt
"""
from __future__ import annotations
import argparse
import copy
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Cfg                              # noqa: E402
from src.models.generator import InpaintGenerator       # noqa: E402
from src.models.nonid import TorchFeatureE, VAEFeatureE  # noqa: E402
from src.models.identity import FacenetID, ArcFaceTorch  # noqa: E402
from src.models.quality import LPIPSMetric             # noqa: E402
from src.models.lora import (apply_lora, lora_params, lora_scale,  # noqa: E402
                             save_lora, set_lora_scale)
from src.data.align import Aligner                     # noqa: E402
from src.models.identity import build_id_evaluator     # noqa: E402
from src.utils import cos_np, grid, to_bgr             # noqa: E402


def make_eye_mask(size, device):
    """512 对齐图上的双眼软掩码（ARC 5 点坐标 / 112 归一化）。"""
    ys = torch.linspace(0, 1, size, device=device)
    xs = torch.linspace(0, 1, size, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    m = torch.zeros((size, size), device=device)
    for cx, cy in ((38.2946 / 112, 51.6963 / 112),
                   (73.5318 / 112, 51.5014 / 112)):
        m = torch.maximum(m, torch.exp(-(((xx - cx) / 0.095) ** 2 +
                                         ((yy - cy) / 0.060) ** 2) / 2))
    return m.clamp(0, 1)[None, None]


def make_crease_mask(size, device):
    """上眼睑窄带（比眼区更窄、更靠上），用于 crease 边缘损失。"""
    ys = torch.linspace(0, 1, size, device=device)
    xs = torch.linspace(0, 1, size, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    m = torch.zeros((size, size), device=device)
    for cx, cy in ((38.2946 / 112, 51.6963 / 112 - 0.030),
                   (73.5318 / 112, 51.5014 / 112 - 0.030)):
        m = torch.maximum(m, torch.exp(-(((xx - cx) / 0.090) ** 2 +
                                         ((yy - cy) / 0.028) ** 2) / 2))
    return m.clamp(0, 1)[None, None]


def face_crop_t(x, mask, pad=0.06):
    """按 mask bbox 裁剪 (B,3,H,W)；同一 bbox 用于原图/生成图。"""
    m = mask[0, 0] > 0.5
    ys, xs = torch.where(m)
    h, w = m.shape
    if ys.numel() < 10:
        return x
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    dy, dx = int((y1 - y0) * pad), int((x1 - x0) * pad)
    y0, y1 = max(0, y0 - dy), min(h, y1 + dy)
    x0, x1 = max(0, x0 - dx), min(w, x1 + dx)
    return x[..., y0:y1, x0:x1]


def sobel_mag(x):
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    gray = gray[:, None]
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                      device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def find_pairs(dirs):
    pairs = []
    for d in dirs or []:
        for orig in sorted(glob.glob(os.path.join(d, "**", "*_00_orig512.png"), recursive=True)):
            base = orig[: -len("_00_orig512.png")]
            mask, xp = base + "_01_mask.png", base + "_04_xprime.png"
            if os.path.isfile(mask) and os.path.isfile(xp):
                pairs.append((orig, mask, xp))
    return pairs


def load_t(path, size):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if bgr.shape[0] != size:
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(rgb).permute(2, 0, 1)[None]


def load_mask(path, size):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    if m.shape[0] != size:
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy((m > 127).astype(np.float32))[None, None]


def freeze(m):
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def edge_loss(x, y, mask):
    """Sobel 边缘差（mask 内）：保留姿态/表情/五官几何。"""
    mx = mask.expand(-1, 3, -1, -1)
    gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device).view(1, 1, 3, 3)
    gy = gx.transpose(2, 3)
    xs = (x * mx).mean(1, keepdim=True)
    ys = (y * mx).mean(1, keepdim=True)
    ex = F.conv2d(xs, gx, padding=1) + F.conv2d(xs, gy, padding=1)
    ey = F.conv2d(ys, gx, padding=1) + F.conv2d(ys, gy, padding=1)
    return (ex - ey).abs().mean()


def color_loss(x, y, mask):
    """mask 内每通道均值/标准差差：保留肤色/光照等非身份外观。"""
    m = mask
    den = m.sum((2, 3)).clamp_min(1.0)
    mx = (x * m).sum((2, 3)) / den
    my = (y * m).sum((2, 3)) / den
    vx = ((x - mx[..., None, None]) ** 2 * m).sum((2, 3)) / den
    vy = ((y - my[..., None, None]) ** 2 * m).sum((2, 3)) / den
    return (mx - my).abs().mean() + (vx.sqrt() - vy.sqrt()).abs().mean()


@torch.no_grad()
def fit_e_mean(E, pairs, size, device, max_n=80):
    E.center = False
    feats = []
    for o, _, _ in pairs[:max_n]:
        feats.append(E(load_t(o, size).to(device)).float().cpu())
    mean = torch.cat(feats, 0).mean(0)
    E.set_mean(mean)
    E.center = True
    return mean


@torch.no_grad()
def validate(G, E, ID, LP, cfg, pairs, size, steps, init_from, out_dir, step,
             tag="val", log_fn=print, score_w_id=2.0, score_w_lpips=0.2,
             id_eval=None, scale=None, base=None, arc_n=20):
    if not pairs:
        return None
    full = lora_scale(G.unet)
    G.unet.eval()
    set_lora_scale(G.unet, full if scale is None else float(scale))
    dev = cfg.device
    vals = {"id": [], "id_arc": [], "nonid": [], "lpips": [], "ssim": []}
    ims, labs = [], []
    for i, (o, m, xp) in enumerate(pairs):
        x0 = load_t(o, size).to(dev)
        mask = load_mask(m, size).to(dev)
        gen = torch.Generator(device=dev).manual_seed(int(cfg.seed) + i)
        with torch.no_grad():
            init_lat = G._encode(x0, mask, gen)[0]
            img, _ = G.generate(x0, mask, seed=int(cfg.seed) + i, steps=steps,
                                init_latent=init_lat, init_from=init_from, verbose=False)
        img = img * mask + x0 * (1 - mask)
        with torch.no_grad():
            vals["id"].append(float((ID(img) * ID(x0)).sum()))
            vals["nonid"].append(float((E(img) * E(x0)).sum()))
            vals["lpips"].append(float(LP(img, x0).mean()))
        a = to_bgr(img)
        b = to_bgr(x0)
        if id_eval is not None and i < arc_n:
            eo, ea = id_eval.embed(b), id_eval.embed_generated(a)
            vals["id_arc"].append(float(cos_np(eo, ea)) if (eo is not None and ea is not None) else float("nan"))
        try:
            from skimage.metrics import structural_similarity as ssim
            vals["ssim"].append(float(ssim(a, b, channel_axis=2, data_range=255)))
        except Exception:
            vals["ssim"].append(float("nan"))
        if i < 4:
            ims += [b, a, to_bgr(load_t(xp, size).to(dev))]
            labs += ["X0", "G", "X'"]
    set_lora_scale(G.unet, full)
    G.unet.train()
    out = {k: float(np.nanmean(v)) for k, v in vals.items() if v}
    out["n"] = len(pairs)
    id_s = out.get("id_arc")
    if id_s is None or id_s != id_s:
        id_s = out.get("id", 0.0)
    if base:
        base_id = base.get("id_arc")
        if base_id is None or base_id != base_id:
            base_id = base.get("id", 0.0)
        d_id = float(base_id - id_s)
        d_non = out["nonid"] - base["nonid"]
        d_lp = max(0.0, out["lpips"] - base["lpips"])
        out["score"] = d_id + 1.0 * d_non - 0.5 * d_lp
        out["pareto"] = bool(out["nonid"] >= base["nonid"] - 0.01
                             and out["lpips"] <= base["lpips"] + 0.01)
    else:
        out["score"] = out["nonid"] - score_w_id * id_s - score_w_lpips * out["lpips"]
        out["pareto"] = True
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if ims:
            cv2.imwrite(os.path.join(out_dir, f"{tag}_{step:04d}.jpg"),
                        grid(ims, cols=3, cell=192, labels=labs))
    log_fn(f"[val {tag} {step}] id={out['id']:.4f} id_arc={out.get('id_arc', float('nan')):.4f} "
           f"nonid={out['nonid']:.4f} lpips={out['lpips']:.4f} ssim={out['ssim']:.4f} "
           f"score={out['score']:.4f} pareto={out.get('pareto')}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair_dirs", nargs="+", required=True)
    ap.add_argument("--val_dirs", nargs="*", default=[])
    ap.add_argument("--cfg", default="configs/default.yaml")
    ap.add_argument("--steps", type=int, default=200, help="训练迭代数")
    ap.add_argument("--gen_steps", type=int, default=30, help="DDIM 步数（与推理一致）")
    ap.add_argument("--rollout", type=int, default=3, help="反向传播的去噪步数")
    ap.add_argument("--init_from", type=float, default=0.35, help="SDEdit 起始比例")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--w_preserve", type=float, default=0.5)
    ap.add_argument("--w_anon", type=float, default=2.0)
    ap.add_argument("--w_id_target", type=float, default=0.0,
                    help="ArcFace 身份目标损失权重：把输出拉向 X'（匿名目标）")
    ap.add_argument("--id_margin", type=float, default=0.2,
                    help="要求 cos(ArcFace(out), ArcFace(X')) >= margin")
    ap.add_argument("--w_pix_target", type=float, default=0.0,
                    help="mask 内像素目标损失：直接把输出拉向 X'")
    ap.add_argument("--w_lpips_pres", type=float, default=0.0,
                    help="LPIPS(out, 原图)：防止 nonid/画质退化")
    ap.add_argument("--w_eye_pres", type=float, default=0.0,
                    help="眼睛区域 L1(out, 原图)：修复眼神/眼睛偏移")
    ap.add_argument("--w_face_lpips", type=float, default=0.0,
                    help="人脸 crop 的 LPIPS(out, 原图)：真正的 nonid 感知保持")
    ap.add_argument("--w_crease", type=float, default=0.0,
                    help="上眼睑 Sobel 边缘差：防止双眼皮被磨平")
    ap.add_argument("--w_qual", type=float, default=0.2,
                    help="LPIPS 目标损失：把输出拉向 X'（不是拉向原图）")
    ap.add_argument("--w_attr", type=float, default=0.5)
    ap.add_argument("--w_edge", type=float, default=0.1, help="边缘/姿态保持")
    ap.add_argument("--w_color", type=float, default=0.1, help="mask 内颜色/光照保持")
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--e_crop", type=float, default=0.8)
    ap.add_argument("--e_center", type=int, default=1)
    ap.add_argument("--e_kind", default="resnet", choices=["resnet", "vae"],
                    help="resnet=ResNet18 特征；vae=冻结 VAE latent（更少身份、动态范围更大）")
    ap.add_argument("--id_kind", default="arcface", choices=["arcface", "facenet"],
                    help="训练身份 loss：arcface=可微 ArcFace（与测试一致）；facenet=旧代理")
    ap.add_argument("--flip", type=int, default=1, help="1=训练时随机水平翻转（数据增强）")
    ap.add_argument("--score_w_id", type=float, default=2.0,
                    help="val 选模: score = nonid - w_id*id - w_lpips*LPIPS")
    ap.add_argument("--score_w_lpips", type=float, default=0.2)
    ap.add_argument("--ema", type=float, default=0.99, help="LoRA EMA 衰减；0=关闭")
    ap.add_argument("--arc_val", type=int, default=20,
                    help="验证时用 ArcFace 计算 id 的最大样本数")
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--val_every", type=int, default=50)
    ap.add_argument("--val_n", type=int, default=4)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--out", default="models/lora_g.pt")
    ap.add_argument("--e_mean_out", default="models/e_mean.pt")
    ap.add_argument("--train_log", dest="log", default="logs/train_g.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init_lora", default="",
                    help="从已有 LoRA 继续训练；空=从原始 G 开始（推荐）")
    a = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    def barrier():
        if world_size > 1:
            dist.barrier()

    random.seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    torch.manual_seed(a.seed + rank)
    torch.cuda.manual_seed_all(a.seed + rank)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.e_mean_out) or ".", exist_ok=True)
    logf = open(a.log, "a", encoding="utf-8") if rank == 0 else None

    def log(msg):
        if rank == 0:
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

    cfg = Cfg.load(a.cfg)
    cfg.device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    cfg.out_dir = "outputs/_train_tmp_ddp"
    # 关键：训练必须从“原始 G”开始，不能把 config 里的旧 LoRA 叠进来
    cfg.lora_path = a.init_lora
    os.makedirs(cfg.out_dir, exist_ok=True)

    log("=" * 70)
    log("[train_g] 加载 G（原始权重）...")
    G = InpaintGenerator(cfg)
    unet, vae = G.unet, G.vae
    if a.grad_ckpt:
        unet.enable_gradient_checkpointing()
        log("[train_g] UNet gradient checkpointing = ON")
    n = apply_lora(unet, rank=a.rank, alpha=a.alpha, trainable=True)
    params = lora_params(unet)
    log(f"[train_g] LoRA 注入 {n} 层, 可训练参数 {sum(p.numel() for p in params)/1e6:.3f} M")
    unet.train()

    E = freeze(TorchFeatureE(cfg.e_backbone, cfg.e_layer, cfg.device,
                             crop=a.e_crop, center=False)).eval()
    if a.e_kind == "vae":
        E = freeze(VAEFeatureE(G.vae, G.scaling, crop=a.e_crop,
                               center=False, in_size=a.size)).eval()
        log(f"[train_g] E = VAE latent (crop={a.e_crop}, frozen)")
    else:
        log(f"[train_g] E = ResNet18 {cfg.e_backbone}/{cfg.e_layer} "
            f"(crop={a.e_crop}, frozen)")
    if a.id_kind == "arcface":
        ID = freeze(ArcFaceTorch(cfg.arcface_onnx, cfg.device)).eval()
        log("[train_g] ID loss = 可微 ArcFace (w600k_r50, torch)")
    else:
        ID = freeze(FacenetID(cfg.device)).eval()
        log("[train_g] ID loss = FaceNet (旧代理)")
    LP = freeze(LPIPSMetric(cfg.lpips_net, cfg.device)).eval()
    try:
        acfg = copy.copy(cfg)
        acfg.device = "cpu"          # 验证用的 MTCNN/ArcFace 放 CPU，省显存
        aligner = Aligner(acfg)
        id_eval = build_id_evaluator(acfg, aligner)
        log("[train_g] ArcFace 验证器就绪 (CPU)")
    except Exception as e:
        aligner, id_eval = None, None
        log("[train_g] ArcFace 验证器不可用 -> 用 FaceNet 选模: " + repr(e)[:100])

    train_pairs = find_pairs(a.pair_dirs)
    val_pairs = find_pairs(a.val_dirs)[:max(0, a.val_n)]
    if not train_pairs:
        raise SystemExit("[train_g] 没找到训练配对（需要 *_00_orig512.png / _01_mask.png / _04_xprime.png）")
    log(f"[train_g] train={len(train_pairs)} val={len(val_pairs)} size={a.size} "
        f"steps={a.steps} rollout={a.rollout} init_from={a.init_from}")

    mean = fit_e_mean(E, train_pairs, a.size, cfg.device)
    if rank == 0:
        torch.save(mean.cpu(), a.e_mean_out)
    log(f"[train_g] E 均值已保存 -> {a.e_mean_out}  shape={tuple(mean.shape)}")

    base_val = None
    barrier()
    if val_pairs and rank == 0:
        base_val = validate(G, E, ID, LP, cfg, val_pairs, a.size, a.gen_steps,
                            a.init_from, os.path.join(cfg.out_dir, "val"), 0,
                            tag="base", log_fn=log, id_eval=id_eval,
                            scale=0.0, arc_n=a.arc_val)
        log("[train_g] baseline val 已记录（LoRA scale=0）")
    barrier()

    with torch.no_grad():
        emb, _ = G._prompt_embeds(cfg.prompt, cfg.negative_prompt)
    cond = emb.to(cfg.device)

    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    ema = [p.detach().clone() for p in params] if a.ema > 0 else None
    if a.resume and os.path.isfile(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        unet.load_state_dict(ck.get("state", ck), strict=False)
        log(f"[train_g] resumed from {a.resume}")

    ddp_unet = DDP(unet, device_ids=[local_rank], output_device=local_rank,
                   find_unused_parameters=True) if world_size > 1 else unet

    scaling = G.scaling
    sched = G.pipe.scheduler
    sched.set_timesteps(a.gen_steps, device=cfg.device)
    ts = sched.timesteps
    i0 = max(0, min(int(round(len(ts) * float(a.init_from))), len(ts) - 1))
    eye_m = make_eye_mask(a.size, cfg.device)
    crease_m = make_crease_mask(a.size, cfg.device)
    k = max(1, min(int(a.rollout), len(ts) - i0))
    log(f"[train_g] 起始 ts[{i0}]/{len(ts)}，反向传播 {k} 步；"
        f"推理也从 init_from={a.init_from:.2f} 起步")
    log("=" * 70)

    best = -1e9
    t_all = time.time()
    opt.zero_grad(set_to_none=True)

    for step in range(1, a.steps + 1):
        pair = train_pairs[((step - 1) * world_size + rank) % len(train_pairs)]
        o, m, xp = pair
        x0 = load_t(o, a.size).to(cfg.device)
        mask = load_mask(m, a.size).to(cfg.device)
        xp_t = load_t(xp, a.size).to(cfg.device)
        if a.flip and random.random() < 0.5:
            x0 = torch.flip(x0, dims=[3])
            mask = torch.flip(mask, dims=[3])
            xp_t = torch.flip(xp_t, dims=[3])

        with torch.no_grad():
            z0 = vae.encode(x0.float()).latent_dist.mode() * scaling
            mlat = vae.encode((x0 * (1 - mask)).float()).latent_dist.mode() * scaling
            mask_lat = F.interpolate(mask, size=z0.shape[-2:], mode="nearest")
            fe0, fep, fid0 = E(x0), E(xp_t), ID(x0)
            fidp = ID(xp_t)

        noise = torch.randn_like(z0)
        zt = sched.add_noise(z0, noise, ts[i0])
        for j in range(k):
            t = ts[i0 + j]
            inp = torch.cat([zt, mask_lat, mlat], dim=1).to(torch.float16)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(cfg.device == "cuda")):
                eps = ddp_unet(inp, t, encoder_hidden_states=cond).sample
            eps = eps.float()
            zt = sched.step(eps, t, zt).prev_sample

        img = vae.decode(zt.float() / scaling).sample.clamp(-1, 1)
        img = img * mask + x0 * (1 - mask)

        fe, fid = E(img), ID(img)
        l_pres = (1.0 - (fe * fe0).sum(-1)).mean()
        l_attr = (1.0 - (fe * fep).sum(-1)).mean()
        cos_id = (fid * fid0).sum(-1)
        l_anon = torch.relu(cos_id - a.tau).mean()
        cos_tgt = (fid * fidp).sum(-1)
        l_id_target = torch.relu(a.id_margin - cos_tgt).mean()
        l_pix_target = (((img - xp_t) * mask) ** 2).mean()
        l_lpips_pres = LP(img, x0).mean()
        l_eye = (((img - x0).abs() * eye_m).sum() /
                 (eye_m.sum() * 3 + 1e-6)).mean()
        cy, cx0 = face_crop_t(img, mask), face_crop_t(x0, mask)
        l_face_lpips = LP(cy, cx0).mean()
        l_crease = (((sobel_mag(img) - sobel_mag(x0)).abs() * crease_m).sum() /
                    (crease_m.sum() + 1e-6)).mean()
        l_qual = LP(img, xp_t).mean()
        l_edge = edge_loss(img, x0, mask) if a.w_edge > 0 else torch.zeros((), device=img.device)
        l_color = color_loss(img, x0, mask) if a.w_color > 0 else torch.zeros((), device=img.device)
        loss = (a.w_preserve * l_pres + a.w_anon * l_anon
                + a.w_id_target * l_id_target + a.w_pix_target * l_pix_target
                + a.w_lpips_pres * l_lpips_pres + a.w_eye_pres * l_eye
                + a.w_face_lpips * l_face_lpips + a.w_crease * l_crease
                + a.w_attr * l_attr + a.w_qual * l_qual
                + a.w_edge * l_edge + a.w_color * l_color)

        (loss / a.accum).backward()
        if step % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                with torch.no_grad():
                    for e, p in zip(ema, params):
                        e.mul_(a.ema).add_(p.detach(), alpha=1.0 - a.ema)

        if rank == 0 and (step % 10 == 0 or step == 1):
            el = time.time() - t_all
            msg = (f"[{step}/{a.steps}] loss={loss.item():.4f} "
                   f"pres={l_pres.item():.4f} id={cos_id.mean().item():+.3f} "
                   f"attr={l_attr.item():.4f} qual={l_qual.item():.3f} "
                   f"edge={l_edge.item():.4f} color={l_color.item():.4f} "
                   f"({el/step:.1f}s/step, 剩{el/step*(a.steps-step)/60:.0f}min)")
            log(msg)

        if rank == 0 and step % max(1, a.save_every) == 0 and step < a.steps:
            tag = os.path.splitext(a.out)[0] + f"_{step}.pt"
            save_lora(unet, tag)
            log(f"[save] {tag}")

        if val_pairs and (step % max(1, a.val_every) == 0 or step == a.steps):
            barrier()
            if rank == 0:
                raw = [p.detach().clone() for p in params] if ema is not None else None
                if ema is not None:
                    with torch.no_grad():
                        for p, e in zip(params, ema):
                            p.data.copy_(e)
                v = validate(G, E, ID, LP, cfg, val_pairs, a.size, a.gen_steps,
                             a.init_from, os.path.join(cfg.out_dir, "val"), step,
                             log_fn=log, score_w_id=a.score_w_id,
                             score_w_lpips=a.score_w_lpips, id_eval=id_eval,
                             base=base_val, arc_n=a.arc_val)
                if v and v.get("pareto", True) and v["score"] > best:
                    best = v["score"]
                    save_lora(unet, a.out)
                    log(f"[save] best(EMA) -> {a.out} (score={best:.4f}, "
                        f"id={v.get('id_arc', v['id']):.4f}, nonid={v['nonid']:.4f})")
                if raw is not None:
                    with torch.no_grad():
                        for p, r in zip(params, raw):
                            p.data.copy_(r)
            barrier()

    if a.steps % max(1, a.accum) != 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            with torch.no_grad():
                for e, p in zip(ema, params):
                    e.mul_(a.ema).add_(p.detach(), alpha=1.0 - a.ema)

    if not val_pairs or best < -1e8:
        if ema is not None:
            with torch.no_grad():
                for p, e in zip(params, ema):
                    p.data.copy_(e)
        save_lora(unet, a.out)
        log(f"[save] 完成（无有效 val，保存最终权重）-> {a.out}")
    log(f"[save] 完成 -> {a.out}  总耗时 {(time.time()-t_all)/60:.1f} min")
    meta = dict(rank=a.rank, alpha=a.alpha, size=a.size, steps=a.steps,
                rollout=a.rollout, gen_steps=a.gen_steps, init_from=a.init_from,
                e_crop=a.e_crop, e_center=a.e_center,
                w_preserve=a.w_preserve, w_anon=a.w_anon, w_attr=a.w_attr,
                w_qual=a.w_qual, w_edge=a.w_edge, w_color=a.w_color,
                w_id_target=a.w_id_target, id_margin=a.id_margin,
                w_pix_target=a.w_pix_target, w_lpips_pres=a.w_lpips_pres,
                w_eye_pres=a.w_eye_pres,
                w_face_lpips=a.w_face_lpips, w_crease=a.w_crease,
                tau=a.tau, ema=a.ema, id_kind=a.id_kind, train_pairs=len(train_pairs),
                val_pairs=len(val_pairs), best_score=best)
    with open(os.path.splitext(a.out)[0] + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log("[meta] " + json.dumps(meta, ensure_ascii=False))
    logf.close()


if __name__ == "__main__":
    main()


