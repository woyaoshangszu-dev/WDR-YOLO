# Dataset access and exact splits

The images in this study come from two third-party datasets. Their creators provide the original downloads:

- [NEU-DET, Northeastern University Surface Defect Database](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/). Obtain the **NEU-DET image-with-annotations** download, not NEU-CLS.
- [GC10-DET, original authors' repository](https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets). The repository contains the authors' dataset download link and citation request.

The dataset creators' pages do not state a clear license permitting a public repository to redistribute the original images. This local project folder contains the prepared images; `.gitignore` excludes them from Git tracking. The exact relative file lists and SHA-256 hashes are under `splits/`, together with preparation scripts.

The NEU-DET experiment uses 1,440 training, 180 validation and 180 test images. The GC10-DET experiment uses a 2,291-image subset split into 1,833/229/229. The split manifests record both image and annotation hashes. They identify the exact files used; they are not a new randomized partition. An already converted YOLO dataset can be verified and copied with `prepare_data.py`. The original GC10 JPG/XML source matching these manifests can be converted with `convert_gc10det.py`.

```bash
python prepare_data.py --dataset neudet --source /path/to/NEU-DET --check-only
python prepare_data.py --dataset gc10det --source /path/to/GC10-DET --check-only
python convert_gc10det.py --source /path/to/original/GC10-DET --output data/gc10det
```

See `../docs/REPRODUCIBILITY.md` for the dataset audit and the scope of the reported metrics. If the original download does not match the recorded hashes, check the dataset version and annotations instead of silently changing the split.
