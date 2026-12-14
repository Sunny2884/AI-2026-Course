# NEW — scripts/build_dataset.py（v2：候选多样性 + 更大掩码 + 可选匿名精修）
"""从原始人脸图批量构造 LoRA 微调数据集（X0 / mask / X' 三元组）

每个样本:
    <stem>_00_orig512.png   对齐后的 512 原图 X0
    <stem>_01_mask.png      重绘掩码
    <stem>_04_xprime.png    监督目标 X'

v2 变化（解决"X' 身份没降 + 候选克隆"）:
  ① --dilate      掩码扩大（默认沿用 cfg，建议 40），让脸型/轮廓可重绘 -> 身份能降
  ② --init_jitter 每个候选在 init_from 上随机抖动 ±v，候选真正分化 -> best-of-K 有意义
  ③ --anon_refine 选中的候选再做一次像素匿名精修（tau 小、w_anon 大、w_keep 中）
                  把 id 压到 ~0，同时 l_keep 锁住表情姿态

用法:
  python scripts\\build_dataset.py --in_dir data\\faces --out_dir data\\dataset_v1 ^
      --init_from 0.45 --init_jitter 0.08 --dilate 40 --candidates 10 ^
      --seeds 0 1 2 --val_n 4 --id_max 0.25 --diff_min 6 --anon_refine 1
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Cfg                              # noqa: E402
from src.pipeline import Anonymizer                     # noqa: E402
from src.candidates import select_target                # noqa: E402
from src.utils import ensure_dir, grid, to_bgr, cos_np  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'third_party/Face-Anonymization'))
from FaceParsing.interface import FaceParsing  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


SEM_LABELS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
SEM_EXCLUDED = [3]


def semantic_mask(parser, x):
    """Official Localized parser mask; x is [3,512,512] or [1,3,512,512]."""
    x_in = x.unsqueeze(0) if x.dim() == 3 else x
    pred = parser(x_in)[0]
    mask = torch.zeros_like(pred, dtype=torch.float32)
    for lab in SEM_LABELS:
        mask = torch.maximum(mask, (pred == lab).float())
    if SEM_EXCLUDED:
        preserve = torch.zeros_like(mask)
        for lab in SEM_EXCLUDED:
            b = (pred == lab).float().cpu().numpy().astype(np.uint8)
            b = cv2.dilate(b, np.ones((7, 7), np.uint8))
            preserve = torch.maximum(preserve, torch.from_numpy(b).to(mask.device).float())
        mask = mask * (1.0 - preserve)
    return mask.unsqueeze(0).unsqueeze(0)


def find_images(in_dir, limit=0):
    out = []
    for e in EXTS:
        out += glob.glob(os.path.join(in_dir, "**", f"*{e}"), recursive=True)
        out += glob.glob(os.path.join(in_dir, "**", f"*{e.upper()}"), recursive=True)
    out = sorted(set(out))
    return out[:limit] if limit > 0 else out


def fmt_dur(sec):
    if sec < 60:
        return f"{sec:.0f}s"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def pixdiff(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def id_sim(az, x0_bgr, bgr):
    """候选/输出 与 源图 的身份余弦（与 select_target 口径一致）"""
    try:
        e0 = az.id_eval.embed(x0_bgr)
        e1 = az.id_eval.embed_generated(bgr)
        if e0 is None or e1 is None:
            return None
        return float(cos_np(e1, e0))
    except Exception:
        return None


def pick_xprime(rows, dmap, id_max, q_min, diff_min, strict):
    allow = []
    for r in rows:
        if r["k"] == 0:
            continue
        if r["sim_id"] > id_max:
            continue
        if r["quality"] < q_min:
            continue
        if dmap.get(r["k"], 0.0) < diff_min:
            continue
        allow.append(r)
    if allow:
        return max(allow, key=lambda r: r["score"]), False, "ok"

    others = [r for r in rows if r["k"] != 0]
    if not others:
        return None, False, "no-candidate"
    if strict:
        return None, False, "gate-failed"
    best = max(others, key=lambda r: r["score"])
    why = []
    if best["sim_id"] > id_max:
        why.append(f"id={best['sim_id']:.2f}>{id_max}")
    if best["quality"] < q_min:
        why.append(f"q={best['quality']:.2f}<{q_min}")
    if dmap.get(best["k"], 0.0) < diff_min:
        why.append(f"diff={dmap.get(best['k'], 0.0):.1f}<{diff_min}")
    return best, True, "relaxed(" + ",".join(why) + ")"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cfg", default="configs/default.yaml")
    ap.add_argument("--lora", default="", help="生成 X' 用的 LoRA；空=原始预训练 G（推荐）")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--candidates", type=int, default=10, help="每张原图候选数（含 k=0）")
    ap.add_argument("--init_from", type=float, default=0.45)
    ap.add_argument("--init_jitter", type=float, default=0.08,
                    help="每个候选在 init_from 上抖动 ±该值（0=关闭）")
    ap.add_argument("--dilate", type=int, default=None,
                    help="掩码膨胀像素（整脸重绘范围）；建议 40（默认沿用配置）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--val_n", type=int, default=4)
    ap.add_argument("--id_max", type=float, default=0.25)
    ap.add_argument("--q_min", type=float, default=0.40)
    ap.add_argument("--diff_min", type=float, default=6.0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--anon_refine", type=int, default=1, help="1=对选中候选做匿名精修")
    ap.add_argument("--refine_iters", type=int, default=120)
    ap.add_argument("--tau_i", type=float, default=0.02, help="精修时的匿名阈值")
    ap.add_argument("--w_anon_i", type=float, default=2.0)
    ap.add_argument("--w_keep_i", type=float, default=1.0, help="精修时贴住起始图的权重")
    ap.add_argument("--gender_gate", type=int, default=0,
                    help="1=要求 X' 与 X0 性别一致；0=关闭（当前只关注 id/nonid）")
    ap.add_argument("--gender_prompt", type=int, default=0,
                    help="1=按源图性别加 male/female；0=关闭（当前不关注性别）")
    ap.add_argument("--age_max", type=float, default=15.0,
                    help="X' 与 X0 的年龄差上限（岁）；<=0 表示不限制")
    ap.add_argument("--preview", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    imgs = find_images(a.in_dir, a.limit)
    if not imgs:
        raise SystemExit(f"[ds] 目录里没有图片: {a.in_dir}")

    cfg = Cfg.load(a.cfg)
    cfg.lora_path = a.lora
    if a.dilate is not None:
        cfg.dilate = int(a.dilate)
    cfg.out_dir = os.path.join(a.out_dir, "_tmp")
    os.makedirs(cfg.out_dir, exist_ok=True)

    print("=" * 72)
    print(f"[ds] 原图 {len(imgs)} 张  seeds={a.seeds}  候选/组={a.candidates}")
    print(f"[ds] init_from={a.init_from}±{a.init_jitter}  dilate={cfg.dilate}  "
          f"steps={a.steps}  anon_refine={bool(a.anon_refine)}")
    print(f"[ds] 预计 {len(imgs) * len(a.seeds)} 组三元组")

    print("[ds] 加载模型（只加载一次）...")
    az = Anonymizer(cfg)
    parser = FaceParsing(cfg.device)

    attr = None
    if a.gender_gate:
        try:
            from src.models.attributes import GenderAgeONNX
            attr = GenderAgeONNX("models/genderage.onnx", norm="auto")
            print("[ds] 性别/年龄门控 = ON")
        except Exception as e:
            print("[ds] 性别门控加载失败 -> 关闭:", repr(e)[:120])

    tr_dir = ensure_dir(os.path.join(a.out_dir, "train"))
    va_dir = ensure_dir(os.path.join(a.out_dir, "val"))
    pv_dir = ensure_dir(os.path.join(a.out_dir, "preview"))
    man_path = os.path.join(a.out_dir, "manifest.csv")
    logf = open(os.path.join(a.out_dir, "build_log.txt"), "a", encoding="utf-8")

    step = max(1, len(imgs) // max(1, a.val_n)) if a.val_n > 0 else 0
    val_set = set(sorted(set(range(0, len(imgs), step)))[: a.val_n]) if step else set()

    header = ["stem", "split", "seed", "src", "xprime_k", "init_used", "sim_nonid",
              "sim_id", "quality", "score", "diff_vs_c0", "refined", "sim_id_after",
              "status", "note"]
    write_header = not os.path.isfile(man_path)
    csvf = open(man_path, "a", newline="", encoding="utf-8-sig")
    w = csv.writer(csvf)
    if write_header:
        w.writerow(header)

    rng = np.random.RandomState(1234)
    t_all = time.time()
    n_ok = n_relax = n_fail = n_skip = 0
    durs = []

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    for i, src in enumerate(imgs):
        stem0 = os.path.splitext(os.path.basename(src))[0]
        split = "val" if i in val_set else "train"
        dst_dir = va_dir if split == "val" else tr_dir
        t0 = time.time()

        eta = f" | 预计剩余 {fmt_dur(sum(durs) / len(durs) * (len(imgs) - i))}" if durs else ""
        print("\n" + "-" * 72)
        print(f"[ds] ({i + 1}/{len(imgs)}) {stem0}  -> {split}{eta}")

        try:
            pack = az.prepare(src)
            sem = semantic_mask(parser, pack["t"])
            if float(sem.sum()) < 100:
                raise RuntimeError("empty semantic mask")
            pack["mask"] = (sem[0, 0].cpu().numpy() * 255).astype(np.uint8)
            pack["mask_t"] = sem.to(cfg.device).float()
        except Exception as e:
            n_fail += 1
            log(f"[ds]   [X] 预处理/语义 mask 失败: {repr(e)[:120]}")
            w.writerow([stem0, split, "", src] + [""] * 9 + ["fail", repr(e)[:60]])
            continue

        cv2.imwrite(os.path.join(pv_dir, f"{stem0}_orig512.jpg"), pack["img512"])
        cv2.imwrite(os.path.join(pv_dir, f"{stem0}_mask.jpg"), pack["mask"])

        for sd in a.seeds:
            stem = f"{stem0}_s{sd}"
            o_p = os.path.join(dst_dir, f"{stem}_00_orig512.png")
            m_p = os.path.join(dst_dir, f"{stem}_01_mask.png")
            x_p = os.path.join(dst_dir, f"{stem}_04_xprime.png")
            if (not a.overwrite) and os.path.isfile(o_p) and os.path.isfile(x_p):
                n_skip += 1
                print(f"[ds]   - s{sd}: 已存在，跳过")
                continue

            # 按源图性别给提示词，降低“男变女/女变男”
            gen_prompt = cfg.prompt
            if attr is not None and a.gender_prompt:
                pr0 = attr.predict(pack["img512"])
                if pr0 is not None:
                    gen_prompt = cfg.prompt + (", male" if int(pr0["g"]) == 1 else ", female")

            base_seed = int(cfg.seed) + 10000 * int(sd)
            g = torch.Generator(device=cfg.device).manual_seed(base_seed)
            init_lat = None
            if a.init_from > 0:
                with torch.no_grad():
                    init_lat = az.G._encode(pack["t"], pack["mask_t"], g)[0]

            # ---- 候选池：k=0 用基准 init_from（参考副本），k>=1 加抖动 -> 恢复多样性 ----
            cands, used_ifv = [], []
            for k in range(max(2, a.candidates)):
                ifv = float(a.init_from)
                if k > 0 and a.init_jitter > 0:
                    ifv = float(np.clip(a.init_from + rng.uniform(-a.init_jitter, a.init_jitter),
                                        0.15, 0.75))
                t_img, _ = az.G.generate(pack["t"], pack["mask_t"],
                                         seed=base_seed + 1000 * k,
                                         steps=a.steps,
                                         init_latent=init_lat,
                                         init_from=ifv,
                                         prompt=gen_prompt,
                                         verbose=(k == 0))
                cands.append(t_img)
                used_ifv.append(ifv)
            bgrs = [to_bgr(c) for c in cands]

            best, rows, _ = select_target(cands, az.E, az.id_eval, cfg, pack["img512"],
                                          attr=attr)
            for r, ifv in zip(rows, used_ifv):
                r["init_used"] = ifv

            # ---- 属性门控：X' 必须与 X0 同性别、年龄差可接受 ----
            gate_note = ""
            rows_for_pick = rows
            if attr is not None:
                pr0 = attr.predict(pack["img512"])
                if pr0 is not None:
                    g0, age0 = int(pr0["g"]), float(pr0["age"])
                    cand_gender, cand_age = {}, {}
                    for r in rows:
                        pr = attr.predict(bgrs[r["k"]])
                        if pr is not None:
                            cand_gender[r["k"]] = int(pr["g"])
                            cand_age[r["k"]] = float(pr["age"])
                            r["gender_match"] = bool(cand_gender[r["k"]] == g0)
                            r["age"] = cand_age[r["k"]]
                            r["age_diff"] = abs(cand_age[r["k"]] - age0)
                    keep = [r for r in rows if r["k"] != 0
                            and r.get("gender_match") is True
                            and (a.age_max <= 0 or r.get("age_diff", 999) <= a.age_max)]
                    if keep:
                        rows_for_pick = keep
                        gate_note = f"gate keep {len(keep)}/{len(rows)}"
                    else:
                        rows_for_pick = [r for r in rows if r["k"] != 0]
                        gate_note = f"gate reject-all -> relaxed ({len(rows_for_pick)})"
                    print(f"[ds]   {gate_note} (g0={g0}, age0={age0:.1f})")

            dmap = {r["k"]: pixdiff(bgrs[r["k"]], bgrs[0]) for r in rows}
            row, relaxed, reason = pick_xprime(rows_for_pick, dmap,
                                               a.id_max, a.q_min, a.diff_min, a.strict)
            if attr is not None and "gate reject-all" in gate_note:
                relaxed = True
                reason = "gate-" + reason
            if row is None:
                n_fail += 1
                log(f"[ds]   [X] s{sd}: 无可用的 X'（{reason}）")
                w.writerow([stem, split, sd, src, "", "", "", "", "", "", "",
                            "", "", "reject", reason])
                if a.preview:
                    labs = [f"#{r['k']} if={r['init_used']:.2f} id={r['sim_id']:+.2f}"
                            for r in rows]
                    cv2.imwrite(os.path.join(pv_dir, f"{stem}_cand.jpg"),
                                grid(bgrs, cols=4, cell=192, labels=labs))
                continue

            k = row["k"]
            bgr_out, id_after, refined = bgrs[k], row["sim_id"], 0

            # ---- 可选：匿名精修（把 id 压下去，同时 l_keep 锁住表情姿态）----
            if a.anon_refine:
                old = (cfg.tau_anon, cfg.w_anon, cfg.refine_iters)
                cfg.tau_anon = float(a.tau_i)
                cfg.w_anon = float(a.w_anon_i)
                cfg.refine_iters = int(a.refine_iters)
                setattr(cfg, "w_keep", float(a.w_keep_i))
                try:
                    t_ref, _ = az.refine(pack, cands[k], cands[k])
                    b_ref = to_bgr(t_ref)
                    s_ref = id_sim(az, pack["img512"], b_ref)
                    if s_ref is not None and s_ref < row["sim_id"]:
                        bgr_out, id_after, refined = b_ref, s_ref, 1
                except Exception as e:
                    log(f"[ds]   [!] 精修失败(保留原候选): {repr(e)[:110]}")
                finally:
                    cfg.tau_anon, cfg.w_anon, cfg.refine_iters = old

            cv2.imwrite(o_p, pack["img512"])
            cv2.imwrite(m_p, pack["mask"])
            cv2.imwrite(x_p, bgr_out)
            if a.preview:
                labs = [f"#{r['k']} if={r['init_used']:.2f} s={r['score']:.2f} "
                        f"id={r['sim_id']:+.2f}" for r in rows]
                cv2.imwrite(os.path.join(pv_dir, f"{stem}_cand.jpg"),
                            grid(bgrs, cols=4, cell=192, labels=labs))
                if refined:
                    cv2.imwrite(os.path.join(pv_dir, f"{stem}_xprime_final.jpg"), bgr_out)
                    cv2.imwrite(os.path.join(pv_dir, f"{stem}_pair.jpg"),
                                grid([pack["img512"], bgr_out], cols=2, cell=256,
                                     labels=["X0", "X' (refined)"]))

            if relaxed:
                n_relax += 1
            else:
                n_ok += 1
            log(f"[ds]   + s{sd}: X'=#{k} if={row['init_used']:.2f} "
                f"id {row['sim_id']:+.3f}->{id_after:+.3f} "
                f"q={row['quality']:.3f} diff={dmap[k]:.1f} "
                f"refined={refined} [{reason}]")
            w.writerow([stem, split, sd, src, k, f"{row['init_used']:.3f}",
                        f"{row['sim_nonid']:.4f}", f"{row['sim_id']:.4f}",
                        f"{row['quality']:.4f}", f"{row['score']:.4f}",
                        f"{dmap[k]:.2f}", refined, f"{id_after:.4f}",
                        "relaxed" if relaxed else "ok", reason])

        dt = time.time() - t0
        durs.append(dt)
        print(f"[ds]   用时 {fmt_dur(dt)}")

    csvf.close()
    logf.close()

    n_tr = len(glob.glob(os.path.join(tr_dir, "*_04_xprime.png")))
    n_va = len(glob.glob(os.path.join(va_dir, "*_04_xprime.png")))
    print("\n" + "=" * 72)
    print(f"[ds] 完成  正常 {n_ok} | 放宽 {n_relax} | 失败 {n_fail} | 跳过 {n_skip}")
    print(f"[ds] train {n_tr} 组 | val {n_va} 组 | 总耗时 {fmt_dur(time.time() - t_all)}")
    print(f"[ds] 清单: {os.path.abspath(man_path)}")
    print(f"[ds] 预览: {os.path.abspath(pv_dir)}")
    print("=" * 72)
    if n_relax:
        print(f"[ds] 提示: {n_relax} 组未过门限（manifest 标 relaxed），可 --strict 重跑或筛掉")


if __name__ == "__main__":
    main()