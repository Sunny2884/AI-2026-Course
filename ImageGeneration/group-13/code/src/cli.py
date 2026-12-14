# FIX-PACK v3.5 — src/cli.py（整文件覆盖）
from __future__ import annotations
import argparse


def add_common(p: argparse.ArgumentParser):
    p.add_argument("--data-root", default=None, help="图片目录(scripts/run_eval.py 等用)")
    p.add_argument("--cfg", default="configs/default.yaml")
    p.add_argument("--img", default=None, help="单张输入图片")
    p.add_argument("--out_dir", "--out-dir", dest="out_dir", default=None)
    p.add_argument("--sd_ckpt", dest="sd_ckpt", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num_candidates", dest="num_candidates", type=int, default=None)
    p.add_argument("--lam", type=float, default=None,
                   help="[旧旋钮] 仅当 guide_scale 为空时生效: scale=guide_unit*lam")
    p.add_argument("--guide_scale", dest="guide_scale", type=float, default=None,
                   help="主旋钮: 每步基准步长（常用 0.05~0.4；单步上限默认 0.5）")
    p.add_argument("--guide_schedule", dest="guide_schedule", default=None,
                   choices=[None, "noise", "linear", "const", "late"],
                   help="late=晚段权重高(推荐)；noise=早段权重高(旧默认)")
    p.add_argument("--guide_from", dest="guide_from", type=int, default=None,
                   help="窗口起点（含），一般保持 0")
    p.add_argument("--guide_until", dest="guide_until", type=int, default=None,
                   help="窗口终点（不含）；不要小于 steps（会把后段切掉）")
    p.add_argument("--guide_take_every", dest="guide_take_every", type=int, default=None)
    p.add_argument("--init_from", dest="init_from", type=float, default=None,
                   help="SDEdit 式结构保持初始化强度 0~0.8（0/缺省=关闭；0.4~0.5 保留姿态表情）")
    p.add_argument("--init_source", dest="init_source", default=None,
                   choices=[None, "orig", "xprime"], help="结构初始化来源（默认 orig）")
    p.add_argument("--mask_mode", dest="mask_mode", default=None, choices=[None, "hull", "hull_hair"])
    p.add_argument("--keep", nargs="*", default=None, help="保留区域: eyes lips nose brows")
    p.add_argument("--keep_regions", dest="keep_regions", nargs="*", default=None)
    p.add_argument("--dilate", type=int, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--device", default=None, choices=[None, "cuda", "cpu"])
    p.add_argument("--e_backbone", dest="e_backbone", default=None)
    # ---- v3.5: LoRA（微调后的生成器）----
    p.add_argument("--lora", dest="lora_path", default=None,
                   help="LoRA 权重路径，如 models/lora_g.pt；不给=用原始 G")
    p.add_argument("--lora_rank", dest="lora_rank", type=int, default=None)
    # ---- 损失权重（透传；v3.3 回调下是真正的"话语权"）----
    p.add_argument("--w_attr", dest="w_attr", type=float, default=None)
    p.add_argument("--w_anon", dest="w_anon", type=float, default=None)
    p.add_argument("--w_preserve", dest="w_preserve", type=float, default=None)
    p.add_argument("--w_qual", dest="w_qual", type=float, default=None)
    p.add_argument("--w_anchor", dest="w_anchor", type=float, default=None)
    p.add_argument("--w_tv", dest="w_tv", type=float, default=None)


def cfg_kwargs(args):
    ks = ["out_dir", "sd_ckpt", "steps", "seed", "num_candidates", "lam",
          "guide_scale", "guide_schedule", "guide_from", "guide_until",
          "guide_take_every", "init_from", "init_source",
          "mask_mode", "dilate", "device", "e_backbone",
          "lora_path", "lora_rank",
          "w_attr", "w_anon", "w_preserve", "w_qual", "w_anchor", "w_tv"]
    kw = {k: getattr(args, k) for k in ks if getattr(args, k, None) is not None}
    if args.keep_regions:
        kw["keep_regions"] = args.keep_regions
    if args.keep is not None:
        kw["keep_regions"] = args.keep
    if args.tau is not None:
        kw["tau_anon"] = args.tau
    return kw