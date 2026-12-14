# FIX-PACK v3.3 — src/candidates.py（整文件覆盖）
"""候选池构建 + 监督图像 X' 的 best-of-K 选择

- 性别门控: 由文件顶部 GENDER_GATE_ENABLED 总开关控制（当前默认 False=屏蔽，
  按需求执行：不加载 genderage、不生成性别提示词候选、X' 选择为纯打分）。
  恢复门控: 把 GENDER_GATE_ENABLED 改为 True 即可（仍受 FACEANON_GENDER_GATE 控制）。
- 可选: set FACEANON_EXCLUDE_BASE_CAND=1 时，选择池排除候选 #0（基线副本），
  避免 X'≈baseline 使监督退化为"保持基线"（默认关闭）。
"""
from __future__ import annotations
import os
import numpy as np
import torch

from .utils import cos_np, to_bgr, to_tensor
from .models.quality import nr_quality_score
from .nonid_metrics import crease_ratio

# ==================== 性别门控总开关 ====================
GENDER_GATE_ENABLED = False   # True = 恢复原门控行为
# ======================================================

_ATTR_CACHE = {}


def _env_flag(name, default):
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "off", "no", "")


def _get_attr(cfg):
    if not GENDER_GATE_ENABLED:
        print("[Attr] 性别门控已屏蔽（GENDER_GATE_ENABLED=False），X' 选择为纯打分")
        return None
    enabled = getattr(cfg, "gender_gate", None)
    if enabled is None:
        enabled = _env_flag("FACEANON_GENDER_GATE", True)
    if not enabled:
        print("[Attr] 性别门控已关闭（FACEANON_GENDER_GATE=0）")
        return None
    path = getattr(cfg, "genderage_path", None) or "models/genderage.onnx"
    if path in _ATTR_CACHE:
        return _ATTR_CACHE[path]
    m = None
    try:
        if os.path.isfile(path):
            from .models.attributes import GenderAgeONNX
            m = GenderAgeONNX(path, norm=getattr(cfg, "genderage_norm", "auto"))
            print(f"[Attr] genderage 已加载（norm={m.norm}, pad={m.pad}），启用候选性别门控")
        else:
            print(f"[Attr] 未找到 {path} -> 跳过性别门控")
    except Exception as e:
        print("[Attr] genderage 加载失败 -> 跳过门控:", repr(e)[:110])
    _ATTR_CACHE[path] = m
    return m


def _gender_prompt_k(cfg):
    if not GENDER_GATE_ENABLED:
        return 0
    v = getattr(cfg, "gender_prompt_candidates", None)
    if v is None:
        v = os.environ.get("FACEANON_GENDER_PROMPT_K", "0")
    try:
        return max(0, int(v))
    except Exception:
        return 0


@torch.no_grad()
def build_candidates(G, image, mask_bin, cfg, n=None, include_baseline=True, extra=None):
    """候选池。k=0 用 cfg.seed（与基线同种）; 其余 seed+1000k；可选性别提示词候选。"""
    n = max(1, int(n or cfg.num_candidates))
    outs = []
    if include_baseline:
        img, _ = G.generate(image, mask_bin, seed=cfg.seed)
        outs.append(img)
        print(f"[candidates] baseline (seed={cfg.seed})", flush=True)
    if extra:
        outs.extend(extra)
    for k in range(1, n):
        img, _ = G.generate(image, mask_bin, seed=cfg.seed + 1000 * k)
        outs.append(img)
        print(f"[candidates] {len(outs)}/{n} (seed={cfg.seed + 1000 * k})", flush=True)

    ng = _gender_prompt_k(cfg)
    if ng > 0:
        base = getattr(cfg, "prompt", "") or ""
        for j, w in enumerate(["male", "female"][:ng]):
            img, _ = G.generate(image, mask_bin, seed=cfg.seed + 7000 + j,
                                prompt=f"{base}, {w}")
            outs.append(img)
            print(f"[candidates] +gender-prompt({w}) (seed={cfg.seed + 7000 + j})", flush=True)
    return outs


@torch.no_grad()
def select_target(cands, E, id_enc, cfg, x0_bgr, attr=None, exclude_base=None):
    """best-of-K 选 X'。returns: (best_idx, rows, bgrs)

    X' 是“匿名目标”，不应等于 baseline 候选 #0；默认排除 #0。
    调试时可设 FACEANON_EXCLUDE_BASE_CAND=0 允许 baseline 参与。
    """
    if attr is None:
        attr = _get_attr(cfg)
    if exclude_base is None:
        exclude_base = _env_flag("FACEANON_EXCLUDE_BASE_CAND", True)

    fe0 = E(to_tensor(x0_bgr, cfg.device))[0].cpu().numpy()
    e_id0 = id_enc.embed(x0_bgr)

    g0 = None
    if attr is not None:
        pr = attr.predict(x0_bgr)
        if pr is not None:
            g0 = int(pr["g"])

    rows, bgrs = [], []
    crease_w = float(os.environ.get("FACEANON_CREASE_WEIGHT", "0.5"))
    crease_min = float(os.environ.get("FACEANON_CREASE_MIN", "0.60"))
    for k, c in enumerate(cands):
        b = to_bgr(c)
        bgrs.append(b)
        fe = E(to_tensor(b, cfg.device))[0].cpu().numpy()
        s_non = cos_np(fe, fe0)
        eid = id_enc.embed_generated(b)
        s_id = cos_np(eid, e_id0) if (eid is not None and e_id0 is not None) else 1.0
        q = nr_quality_score(b)
        s_crease = crease_ratio(x0_bgr, b)

        gm = gg = gc = None
        if attr is not None and g0 is not None:
            pr = attr.predict(b)
            if pr is not None:
                gg = int(pr["g"])
                gc = float(pr["conf"])
                gm = bool(gg == g0)

        rows.append(dict(
            k=k,
            sim_nonid=float(s_non),
            sim_id=float(s_id),
            quality=float(q),
            crease_sim=float(s_crease),
            score=float(cfg.alpha * s_non - cfg.beta * s_id
                        + cfg.gamma * q + crease_w * s_crease),
            gender_match=gm, gender_g=gg, gender_conf=gc,
        ))

    pool = [r for r in rows if r.get("gender_match") is True] or rows
    if crease_min > 0:
        pool_crease = [r for r in pool if r.get("crease_sim", 1.0) >= crease_min]
        if pool_crease:
            pool = pool_crease
        else:
            print(f"[crease] 没有候选 >= {crease_min:.2f}，回退常规选择")
    if exclude_base:
        pool_no0 = [r for r in pool if r["k"] != 0]
        if pool_no0:
            pool = pool_no0
            print(f"[X'] 排除 baseline 候选 #0；X' 从 {len(pool)} 个非基线候选中选")
        else:
            print("[X'] 没有非基线候选，回退 baseline")

    best = int(max(pool, key=lambda r: r["score"])["k"])

    if attr is not None and g0 is not None:
        n_match = sum(1 for r in rows if r.get("gender_match") is True)
        if n_match == 0:
            print(f"[Attr] 警告：{len(rows)} 个候选性别均与源不一致，已回退为常规选择")
        else:
            print(f"[Attr] 候选性别一致 {n_match}/{len(rows)}，选中候选 #{best}")
    return best, rows, bgrs