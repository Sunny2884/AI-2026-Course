# Third-party notices

This repository contains selected code from the following third-party project for
reproduction of the face-parsing experiments:

- **Face-Anonymization / FaceParsing**
  - Source: https://github.com/parham1998/Face-Anonymization
  - Included files: `third_party/Face-Anonymization/FaceParsing/`
  - Purpose: FaceParseNet50 19-class face parsing and `38_G.pth` weight loading.
  - The upstream repository's own license and terms apply to these files. No
    upstream license file was present in the version used for this experiment;
    check the upstream repository before public redistribution.

The following assets are **not** included in this repository and remain subject
to their own licenses/terms:

- FFHQ dataset: Karras et al., CVPR 2019;
- Stable Diffusion Inpainting (`runwayml/stable-diffusion-inpainting`);
- ArcFace / InsightFace `w600k_r50.onnx`;
- FaceNet (`facenet-pytorch`);
- LPIPS;
- Gender/age ONNX model (`genderage.onnx`);
- Project LoRA checkpoints and non-identity statistics.

The code authored for this project is provided for course/experimental
reproduction. No license is asserted here over third-party components; if you
plan to publish or redistribute the combined repository, review the upstream
licenses and add a project license of your choice.
