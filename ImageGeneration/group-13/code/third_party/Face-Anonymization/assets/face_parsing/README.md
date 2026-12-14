# FaceParsing 权重

`FaceParsing` 代码在 `FaceParsing/` 目录，权重文件不随包提供。请运行：

```bash
python scripts/download_parser.py
```

脚本会把 `38_G.pth` 下载到：

```text
third_party/Face-Anonymization/assets/face_parsing/38_G.pth
```

如果 Google Drive 下载受限，请从原 `face_anon` 工程的同一路径复制该文件。`FaceParsing/interface.py` 固定读取 `assets/face_parsing/38_G.pth`（相对项目根目录），因此运行目录应为项目根目录。

本目录的语义掩码逻辑使用 19 类解析结果，可编辑类别为 `[1,2,3,4,5,6,7,10,11,12]`，并排除类别 3（眼镜）及做 7×7 膨胀。
