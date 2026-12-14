import re
import sys
from pathlib import Path
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

FILE_ID = "1neFVTZCWZcCeIoYA7V3i1Kk3DqaK4iei"
OUT = Path("/home/chy/face_anon/third_party/Face-Anonymization/assets/face_parsing/38_G.pth")
OUT.parent.mkdir(parents=True, exist_ok=True)
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0"})
view = f"https://drive.google.com/uc?export=download&id={FILE_ID}"
r = s.get(view, verify=False, timeout=60)
print("view", r.status_code, len(r.text), flush=True)
html = r.text
uuid = re.search(r'name="uuid" value="([^"]+)"', html)
action = re.search(r'<form[^>]+action="([^"]+)"', html)
print("uuid", uuid.group(1) if uuid else None, "action", action.group(1) if action else None, flush=True)
if not uuid or not action:
    print(html[:1000])
    sys.exit(2)
params = {"id": FILE_ID, "export": "download", "confirm": "t", "uuid": uuid.group(1)}
url = action.group(1)
with s.get(url, params=params, verify=False, stream=True, timeout=(30, 300)) as resp:
    print("download", resp.status_code, resp.headers.get("Content-Type"), resp.headers.get("Content-Length"), flush=True)
    if "text/html" in (resp.headers.get("Content-Type") or ""):
        print(resp.text[:1000])
        sys.exit(3)
    n = 0
    with OUT.open("wb") as f:
        for chunk in resp.iter_content(1 << 20):
            if chunk:
                f.write(chunk)
                n += len(chunk)
                if n % (10 << 20) < (1 << 20):
                    print("bytes", n, flush=True)
print("saved", OUT, OUT.stat().st_size, flush=True)

