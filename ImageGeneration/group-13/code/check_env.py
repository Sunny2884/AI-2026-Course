"""环境自检: python check_env.py"""
import importlib, os, sys, platform

def v(mod, attr="__version__"):
    try:
        m = importlib.import_module(mod)
        return getattr(m, attr, "ok")
    except Exception as e:
        return f"缺失({type(e).__name__})"

print("=" * 60)
print("Python     :", sys.version.split()[0], "|", platform.system())
for m in ["torch", "torchvision", "diffusers", "transformers", "cv2", "numpy",
          "insightface", "onnxruntime", "lpips", "scipy", "skimage", "sklearn", "gradio"]:
    print(f"{m:14s}:", v(m))
try:
    import torch
    print("-" * 60)
    print("CUDA 可用  :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU        :", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print(f"显存       : {free/2**30:.1f} / {total/2**30:.1f} GB (空闲/总)")
    print("PyTorch CUDA:", torch.version.cuda)
except Exception as e:
    print("torch 检查失败:", e)

print("-" * 60)
try:
    import onnxruntime as ort
    print("ORT provider:", ort.get_available_providers())
except Exception as e:
    print("onnxruntime 检查失败(可接受, 会退回 CPU):", e)

for p in [os.path.expanduser("~/.insightface/models/buffalo_l"),
          os.path.expanduser("~/.cache/huggingface/hub")]:
    print(("存在  " if os.path.exists(p) else "未发现") + " " + p)
print("=" * 60)