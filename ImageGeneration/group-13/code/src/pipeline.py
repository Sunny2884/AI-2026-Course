# FIX-PACK v3.4 — src/pipeline.py（整文件覆盖）
from __future__ import annotations
import os
import time
import numpy as np
import cv2
import torch

from .config import Cfg
from .utils import (ensure_dir, save_json, seed_all, strip, grid, to_bgr, to_tensor)
from .data.align import Aligner, transform_bbox
from .data.mask import build_mask
from .models.identity import FacenetID, build_id_evaluator
from .models.nonid import TorchFeatureE
from .models.quality import LPIPSMetric
from .models.generator import InpaintGenerator
from .losses.bundle import LossBundle
from .guidance.callback import AdaptiveGradientGuidance
from .candidates import build_candidates, select_target
from .refine import refine_pixel
from .evaluate import compute_metrics


class Anonymizer:
    """总调度：prepare -> baseline -> candidates -> X' -> guided -> refine -> metrics"""

    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        seed_all(cfg.seed)
        ensure_dir(cfg.out_dir)
        print("=" * 64)
        print("初始化各模块 ...")
        self.aligner = Aligner(cfg)
        self.id_eval = build_id_evaluator(cfg, self.aligner)
        self.id_cross = FacenetID(cfg.device)
        self.E = TorchFeatureE(cfg.e_backbone, cfg.e_layer, cfg.device)
        self.lpips = LPIPSMetric(cfg.lpips_net, cfg.device)
        self.G = InpaintGenerator(cfg)
        print("初始化完成")
        print("=" * 64)

    # ---------------- 预处理 ----------------
    def prepare(self, img_path: str) -> dict:
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"读不到图片: {img_path}")
        f = self.aligner.primary_face(bgr)
        if f is None:
            raise RuntimeError(f"未检测到人脸: {img_path}")
        img512, M = self.aligner.warp_from_kps(bgr, f["kps5"], 512)
        kps512 = cv2.transform(np.asarray(f["kps5"], np.float32).reshape(1, -1, 2), M)[0]
        bbox512 = transform_bbox(f["bbox"], M)
        lms = f["lms106"] if f.get("lms106") is not None else kps512
        mask = build_mask(lms, (512, 512), mode=self.cfg.mask_mode,
                          keep=self.cfg.keep_regions, dilate=self.cfg.dilate,
                          bbox=bbox512)
        mask_t = (torch.from_numpy(mask).float() / 255.0).view(1, 1, 512, 512).to(self.cfg.device)
        return dict(path=img_path, bgr=bgr, kps5=f["kps5"], img512=img512,
                    lms512=lms, mask=mask, mask_t=mask_t,
                    t=to_tensor(img512, self.cfg.device),
                    img112=cv2.resize(img512, (112, 112), interpolation=cv2.INTER_AREA))

    # ---------------- 各阶段 ----------------
    def baseline(self, pack):
        return self.G.generate(pack["t"], pack["mask_t"], seed=self.cfg.seed)

    def candidates(self, pack, n=None):
        return build_candidates(self.G, pack["t"], pack["mask_t"], self.cfg, n=n)

    def select(self, pack, cands):
        return select_target(cands, self.E, self.id_eval, self.cfg, pack["img512"])

    def guided(self, pack, x_prime_t, init_from=None, init_source=None):
        cfg = self.cfg
        init_from = float(getattr(cfg, "init_from", 0.0) if init_from is None else init_from)
        init_source = str(init_source or getattr(cfg, "init_source", "orig")).lower()

        init_latent = None
        if init_from > 0:
            src = x_prime_t if init_source == "xprime" else pack["t"]
            gen = torch.Generator(device=cfg.device).manual_seed(int(cfg.seed))
            with torch.no_grad():
                init_latent = self.G._encode(src, pack["mask_t"], gen)[0]
            print(f"[X'] 结构保持初始化: source={init_source}, init_from={init_from:.2f}", flush=True)

        losses = LossBundle(self.cfg, self.E, self.id_cross, self.lpips,
                            pack["t"], x_prime_t, self.cfg.device)
        gd = AdaptiveGradientGuidance(self.cfg, losses, self.G.vae,
                                      self.G.scaling, self.G.sigma,
                                      mask_lat=pack.get("mask_t"))
        img, info = self.G.generate(pack["t"], pack["mask_t"], seed=self.cfg.seed,
                                    guidance=gd, init_latent=init_latent,
                                    init_from=init_from)
        return img, info, gd.history

    def refine(self, pack, base_img, x_prime_t):
        return refine_pixel(self.cfg, base_img, x_prime_t, pack["t"],
                            self.E, self.id_cross, self.lpips)

    # ---------------- 完整流程 ----------------
    def run(self, img_path, do_guided=True, do_refine=False, save=True):
        t_all = time.time()
        pack = self.prepare(img_path)
        res = dict(path=img_path, img512=pack["img512"], mask=pack["mask"])

        t0 = time.time()
        base_img, _ = self.baseline(pack)
        res["baseline"] = to_bgr(base_img)
        res["t_baseline"] = time.time() - t0

        t0 = time.time()
        cands = self.candidates(pack)
        best, rows, cands_bgr = self.select(pack, cands)
        res.update(candidates=cands_bgr, xprime_rows=rows, xprime_bgr=cands_bgr[best],
                   xprime_idx=best, t_candidates=time.time() - t0)
        print(f"[X'] 选中候选 #{best} -> 非身份 {rows[best]['sim_nonid']:.3f} | "
              f"身份 {rows[best]['sim_id']:.3f} | 质量 {rows[best]['quality']:.3f}")
        if best == 0:
            print("[X'] [!] 警告: 选中的是与 baseline 同 seed 的候选 #0 —— "
                  "若 _04_xprime 与 _02_baseline 几乎一致，X' 监督会退化为'保持基线'。"
                  "可增大 K/换 seed；或 set FACEANON_EXCLUDE_BASE_CAND=1 排除候选 #0。")

        if best == 0:
            print("[X'] [!] 警告: 没有可用的非 baseline 目标；"
                  "跳过 guidance，避免 guided≈baseline 的假 Demo。")
            do_guided = False

        x_prime_t = cands[best]
        last = base_img
        if do_guided:
            t0 = time.time()
            g_img, g_info, g_hist = self.guided(pack, x_prime_t)
            res["guided"] = to_bgr(g_img)
            res["guided_history"] = g_hist
            res["t_guided"] = time.time() - t0
            last = g_img
            self._report_guided(res, base_img, g_img, g_hist)
        if do_refine:
            t0 = time.time()
            r_img, r_logs = self.refine(pack, last, x_prime_t)
            res["refined"] = to_bgr(r_img)
            res["refine_logs"] = r_logs
            res["t_refine"] = time.time() - t0

        metrics = {}
        for name in ("baseline", "guided", "refined"):
            if name in res:
                metrics[name] = compute_metrics(self.cfg, self.aligner, pack["img512"],
                                                res[name], self.E, self.id_eval,
                                                self.id_cross, self.lpips)
        res["metrics"] = metrics
        res["t_total"] = time.time() - t_all
        if save:
            self.save(pack, res)
        self.print_summary(metrics)
        return res

    @staticmethod
    def _report_guided(res, base_img, g_img, g_hist):
        steps_done = sum(1 for h in g_hist if not h.get("skipped"))
        w_total = float(sum(h.get("w", 0.0) for h in g_hist))
        d = (g_img - base_img).abs()
        dm = float(d.mean()) * 127.5
        dmax = float(d.max()) * 127.5
        res["guided_steps"] = steps_done
        res["guided_w_total"] = w_total
        res["guided_diff_mean"] = dm
        print(f"[X'] guided 步数={steps_done}  Σw={w_total:.3f}  "
              f"像素差 mean={dm:.2f}/255 max={dmax:.0f}/255")
        if dm < 1.0:
            print("[X'] [!] guided≈baseline（<1/255）。排查顺序: "
                  "① [guide] 行 source 是否为 ENV（先 set FACEANON_GUIDE_SCALE=）；"
                  "② schedule 是否 late、窗口是否被 --guide_until 切短；"
                  "③ 极端验证: set FACEANON_GUIDE_SCALE_MAX=3 后 --guide_scale 1.0。")
        elif dm < 3.0:
            print("[X'] 引导偏弱（1~3/255）: 把 --guide_scale 加倍再扫（0.2/0.4）。")
        else:
            print("[X'] 引导已产生可见变化（>=3/255）。")

    # ---------------- 保存 / 打印 ----------------
    def save(self, pack, res):
        out = ensure_dir(self.cfg.out_dir)
        img_dir = ensure_dir(os.path.join(out, "images"))
        stem = os.path.splitext(os.path.basename(res["path"]))[0]

        cv2.imwrite(f"{img_dir}/{stem}_00_orig512.png", res["img512"])
        cv2.imwrite(f"{img_dir}/{stem}_01_mask.png", res["mask"])
        cv2.imwrite(f"{img_dir}/{stem}_02_baseline.png", res["baseline"])
        cand_grid = grid(res["candidates"], cols=4, cell=256,
                         labels=[f"#{r['k']} s={r['score']:.3f} id={r['sim_id']:.2f} "
                                 f"nonid={r['sim_nonid']:.2f}" for r in res["xprime_rows"]])
        cv2.imwrite(f"{img_dir}/{stem}_03_candidates.png", cand_grid)
        cv2.imwrite(f"{img_dir}/{stem}_04_xprime.png", res["xprime_bgr"])
        imgs = [res["img512"], res["baseline"], res["xprime_bgr"]]
        labs = ["orig", "baseline", "X'"]
        if "guided" in res:
            cv2.imwrite(f"{img_dir}/{stem}_05_guided.png", res["guided"])
            imgs.append(res["guided"])
            labs.append("guided")
        if "refined" in res:
            cv2.imwrite(f"{img_dir}/{stem}_06_refined.png", res["refined"])
            imgs.append(res["refined"])
            labs.append("refined")
        cv2.imwrite(f"{img_dir}/{stem}_07_compare.png", strip(imgs, labs, h=360))

        self.cfg.save(os.path.join(out, "config_used.yaml"))
        save_json(res["metrics"], os.path.join(out, f"metrics_{stem}.json"))
        save_json({k: v for k, v in res.items()
                   if k in ("path", "xprime_idx", "xprime_rows", "t_baseline",
                            "t_candidates", "t_guided", "t_refine", "t_total",
                            "guided_steps", "guided_w_total", "guided_diff_mean",
                            "guided_history")},
                  os.path.join(out, f"info_{stem}.json"))
        print(f"[save] 结果已写入 {img_dir}")

    @staticmethod
    def print_summary(metrics):
        print("-" * 64)
        print(f"{'':10s}{'id↓':>10s}{'nonid↑':>10s}{'LPIPS↓':>10s}{'SSIM↑':>10s}{'NME↓':>10s}")
        for k, v in metrics.items():
            f = lambda x: "  -  " if x is None else f"{x:.3f}"
            print(f"{k:10s}{f(v['id_sim_arcface']):>10s}{f(v['nonid_sim_E']):>10s}"
                  f"{f(v['lpips']):>10s}{f(v['ssim']):>10s}{f(v['nme']):>10s}")
        print("-" * 64)