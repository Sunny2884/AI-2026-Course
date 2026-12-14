# FIX-PACK v3.6 — src/models/generator.py（整文件覆盖）
from __future__ import annotations
import os
import torch
import torch.nn.functional as F


class InpaintGenerator:
    """Stable Diffusion inpainting 的手写去噪循环（为了在任意步插入梯度引导）。

    9 通道 UNet 输入 = [带噪 latent(4), mask(1), masked-image latent(4)]

    v3.4: SDEdit 式结构保持初始化 init_latent / init_from
    v3.5: 可选加载 LoRA 适配器（cfg.lora_path）
    v3.6: generate() 增加 verbose 开关（批量造数据时只有 k==0 打印起步信息）
    """

    def __init__(self, cfg):
        from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
        self.cfg = cfg
        base_kwargs = dict(torch_dtype=torch.float16, safety_checker=None)
        variant = getattr(cfg, "variant", "fp16")
        try:
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                cfg.sd_ckpt, variant=variant, **base_kwargs)
            print(f"[Generator] 使用权重 variant={variant}")
        except Exception as e:
            print(f"[Generator] variant={variant} 加载失败 -> 回退默认权重:", repr(e)[:140])
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(cfg.sd_ckpt, **base_kwargs)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to(cfg.device)
        self.pipe.vae.to(torch.float32)          # VAE 保持 fp32 -> 梯度稳定
        try:
            self.pipe.enable_attention_slicing()
        except Exception:
            pass
        try:
            self.pipe.vae.enable_slicing()
        except Exception:
            pass
        for mod in (self.pipe.vae, self.pipe.unet, self.pipe.text_encoder):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.vae, self.unet = self.pipe.vae, self.pipe.unet
        self.scaling = self.vae.config.scaling_factor
        self.alphas_cumprod = self.pipe.scheduler.alphas_cumprod.to(cfg.device)

        # ---------------- v3.5: 加载 LoRA（微调后的 G） ----------------
        lora = str(getattr(cfg, "lora_path", "") or "").strip()
        if lora:
            from .lora import apply_lora
            if not os.path.isfile(lora):
                print(f"[LoRA] 未找到 {lora} -> 使用原始 G（预训练版本）")
            else:
                n = apply_lora(self.unet, path=lora,
                               rank=int(getattr(cfg, "lora_rank", 4) or 4),
                               alpha=float(getattr(cfg, "lora_alpha", 4.0) or 4.0),
                               trainable=False)
                print(f"[LoRA] 已加载 {lora}（{n} 层适配器）-> G 为微调后版本")
        else:
            print("[LoRA] 未指定 lora_path -> 使用原始 G（预训练版本）")
        # -------------------------------------------------------------

        print(f"[Generator] {cfg.sd_ckpt} 就绪, unet_in_channels={self.unet.config.in_channels}")

    @property
    def device(self):
        return self.cfg.device

    # ---------- 工具 ----------
    def _prompt_embeds(self, prompt, negative):
        pipe = self.pipe
        try:
            return pipe.encode_prompt(prompt=prompt, device=self.device,
                                      num_images_per_prompt=1,
                                      do_classifier_free_guidance=True,
                                      negative_prompt=negative)
        except TypeError:
            return pipe.encode_prompt(prompt, self.device, 1, True, negative)

    @torch.no_grad()
    def _encode(self, image, mask_bin, gen):
        img32 = image.to(torch.float32)
        lat = self.vae.encode(img32).latent_dist.sample(generator=gen) * self.scaling
        masked = img32 * (1.0 - mask_bin)
        mlat = self.vae.encode(masked).latent_dist.sample(generator=gen) * self.scaling
        mask_lat = F.interpolate(mask_bin.to(torch.float32), size=lat.shape[-2:], mode="nearest")
        return lat, mlat, mask_lat

    def sigma(self, t) -> float:
        """第 t 步的噪声尺度 sqrt(1-ᾱ_t)，用作自适应引导权重 σ_t"""
        ab = self.alphas_cumprod[int(t)].float().clamp(0, 1)
        return float((1.0 - ab).sqrt())

    # ---------- 主循环 ----------
    def generate(self, image, mask_bin, guidance=None, seed=None, steps=None,
                 prompt=None, negative=None, init_latent=None, init_from=0.0,
                 verbose=True):
        """
        image      : (1,3,512,512) in [-1,1]
        mask_bin   : (1,1,512,512) 0/1, 1=需要重绘
        guidance   : callable(z_prev, z0_hat, t, step) -> (z_prev', log_dict) 或 None
        init_latent: (1,4,h,w) 结构保持初始化 latent（None=纯随机起步）
        init_from  : 0~1 结构初始化强度（0=关闭）
        verbose    : 是否打印 SDEdit 起步信息（批量造数据时可关）
        return     : (image_tensor, info)
        """
        cfg = self.cfg
        steps = int(steps or cfg.steps)
        seed = cfg.seed if seed is None else seed
        prompt = prompt or cfg.prompt
        negative = negative or cfg.negative_prompt
        dev = self.device
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        with torch.no_grad():
            z0, mlat, mask_lat = self._encode(image, mask_bin, gen)
            emb, neg_emb = self._prompt_embeds(prompt, negative)
            if cfg.text_cfg > 0:
                cond = torch.cat([neg_emb, emb], dim=0)     # 顺序: [uncond, cond]
            else:
                cond = emb

        sched = self.pipe.scheduler
        sched.set_timesteps(steps, device=dev)
        ts = sched.timesteps
        noise = torch.randn(z0.shape, generator=gen, device=dev, dtype=z0.dtype)

        # ---- v3.4: 结构保持初始化（SDEdit 式部分加噪起步） ----
        i0 = 0
        if init_latent is not None and float(init_from or 0.0) > 0:
            i0 = max(0, min(int(round(len(ts) * float(init_from))), len(ts) - 1))
            init_latent = init_latent.to(device=dev, dtype=z0.dtype)
            zt = sched.add_noise(init_latent, noise, ts[i0])
            if verbose:
                print(f"[Generator] SDEdit 初始化: 从 ts[{i0}]/{len(ts)} 起步, "
                      f"实际去噪 {len(ts) - i0} 步 (init_from={float(init_from):.2f})",
                      flush=True)
        else:
            zt = sched.add_noise(z0, noise, ts[0])

        logs = []
        for i, t in enumerate(ts):
            if i < i0:
                continue
            inp = torch.cat([zt, mask_lat, mlat], dim=1).to(torch.float16)
            if cfg.text_cfg > 0:
                inp = torch.cat([inp, inp], dim=0)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=(dev == "cuda")):
                eps = self.unet(inp, t, encoder_hidden_states=cond).sample
            eps = eps.float()
            if cfg.text_cfg > 0:
                e_uncond, e_cond = eps.chunk(2)  # 拼接顺序 = [负向, 正向]
                eps = e_uncond + cfg.text_cfg * (e_cond - e_uncond)

            ab = self.alphas_cumprod[int(t)].to(zt.dtype).clamp(1e-8, 1.0)
            z0_hat = (zt - (1 - ab).sqrt() * eps) / ab.sqrt()
            z_prev = sched.step(eps, t, zt).prev_sample

            if guidance is not None and (i % max(1, cfg.guide_take_every) == 0):
                z_prev, log = guidance(z_prev, z0_hat, t, i)
                logs.append(log)
            zt = z_prev

        with torch.no_grad():
            out = self.vae.decode(zt.to(torch.float32) / self.scaling).sample
        return out.clamp(-1, 1), dict(logs=logs, steps=steps, seed=int(seed),
                                      init_from=float(init_from or 0.0), i0=int(i0))