"""下载 ArcFace(ONNX) 权重 w600k_r50.onnx —— 免编译 insightface。
用法: python scripts\\download_models.py
"""
import argparse
import os
import sys
import urllib.request
import zipfile

ZIPS = [
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "https://hf-mirror.com/public-data/insightface/resolve/main/models/buffalo_l.zip",
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l.zip",
]
ONNX_DIRECT = [
    "https://hf-mirror.com/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
]
WANT = ["w600k_r50.onnx"]


def fetch(url, dst, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dst, "wb") as f:
        n = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            n += len(b)
            print(f"\r  ...{n / 1e6:.1f} MB", end="", flush=True)
    print()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models", help="输出目录")
    ap.add_argument("--url", default=None, help="自定义下载地址（zip 或 onnx）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    target = os.path.join(a.out, "w600k_r50.onnx")
    if os.path.isfile(target) and os.path.getsize(target) > 1e6:
        print("已存在:", target)
        return

    for u in ([a.url] if a.url else []) + ZIPS:
        if not u:
            continue
        tmp = os.path.join(a.out, "_tmp.zip")
        try:
            print("下载:", u)
            fetch(u, tmp)
            with zipfile.ZipFile(tmp) as z:
                for name in z.namelist():
                    base = os.path.basename(name)
                    if base in WANT:
                        with z.open(name) as src, open(os.path.join(a.out, base), "wb") as dst:
                            dst.write(src.read())
                        print("解出:", base)
            os.remove(tmp)
            if os.path.isfile(target):
                print("OK ->", os.path.abspath(target))
                return
        except Exception as e:
            print("  失败:", repr(e)[:140])

    for u in ([a.url] if a.url else []) + ONNX_DIRECT:
        if not u:
            continue
        try:
            print("尝试直连 onnx:", u)
            fetch(u, target)
            if os.path.getsize(target) > 1e6:
                print("OK ->", os.path.abspath(target))
                return
        except Exception as e:
            print("  失败:", repr(e)[:140])

    print("\n自动下载全部失败。请手动操作：")
    print(" 1) 浏览器打开 https://github.com/deepinsight/insightface/releases/tag/v0.7")
    print(" 2) 下载 buffalo_l.zip 并解压")
    print(f" 3) 把其中的 w600k_r50.onnx 放进 {os.path.abspath(a.out)}")
    sys.exit(1)


if __name__ == "__main__":
    main()