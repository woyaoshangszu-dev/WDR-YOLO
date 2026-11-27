# Reproducibility and result provenance

This folder packages the architecture, local evaluation implementation, exact dataset split manifests, one tensor-only checkpoint for the final NEU-DET WDR-YOLOv8 model, and historical experiment summaries. The original PyCharm project was left in place.

## Verified observations

* Final WDR-YOLOv8 on the NEU-DET **test** split (180 images): P 78.4296%, R 65.9697%, mAP@0.5 75.4329%. This reproduces the manuscript's rounded 78.4/66.0/75.4.
* The historical four-position WTConv NEU-DET row has P 79.5660%, R 65.4840%, mAP@0.5 74.3796%. The manuscript's corresponding P=71.6% appears to be a transcription error. See `results/release_verification/wtconv_all4_neudet_test/`.
* The expected original NEU-DET baseline, WTConv-only and RepDetectReg-only checkpoint files were absent from their recorded ablation run folders. Historical CSV numbers are preserved, but a complete re-evaluation of those rows is not claimed.

## Dataset scope and splits

NEU-DET uses 1,440/180/180 images for train/validation/test. The GC10-DET subset used here has 1,833/229/229 images. Manifests under `splits/` contain relative image and label paths plus SHA-256 hashes. No cross-split byte-identical image or filename overlap was detected. This does not rule out visually near-duplicate images. One orphan GC10 test label without a matching image was excluded from the manifest. The raw GC10 conversion follows annotation filenames and hashes; it does **not** perform image-content deduplication. `convert_gc10det.py` was tested against the available raw source and reproduced all 2,291 recorded image/label pairs and split assignments.

Use `prepare_data.py` for an already converted YOLO dataset and `convert_gc10det.py` for the matching raw GC10 JPG/XML source. Neither script creates a new split. Dataset images are present in this local folder but excluded from Git tracking.

## Architecture and training caveats

The final network has C2f_WTConvResidual at backbone stages P3/P4, C2f_DWR at four neck C2f positions, and RepDetectReg at the first convolution of each box-regression branch. The first scale has an identity branch only when dimensions permit it. Native custom module names remain unchanged so historic checkpoints load.

The archived multilevel WTConv v2 fixes subband ordering to channel-major LL/LH/HL/HH. Earlier multilevel results that used a first-C-channel approximation are not valid as direct depth comparisons. Historic one-level and 2-4-level depth runs also differed in batch size and early-stopping patience. Therefore the old depth table does not establish a controlled superiority of one decomposition level; rerun all levels under the same training settings for such a claim.

The local loss implementation is retained in the vendor snapshot. It must not be replaced by stock Ultralytics for exact training reproduction. The historical FPS measurement is separate from the new `benchmark.py` forward-only timing. FLOPs estimated by THOP may omit functional Haar and elementwise work.

## Verification performed

The release checks covered 18 model-config forward/fuse cases, Haar reconstruction and gradients, strict state-dictionary loading, CPU prediction agreement with trusted original checkpoints, a short training/resume run, image prediction, GPU benchmark smoke testing, and data-manifest checks. These checks were performed before reducing the distributed checkpoints to one file. Only the final NEU-DET WDR-YOLOv8 checkpoint is retained in this folder; the GC10-DET checkpoint files are not distributed. See `results/release_verification/` for machine-readable evaluation metrics. These checks are evidence of code portability and checkpoint behavior; they are not independent repetitions of every historic training run.

Use the single `pyttorch` environment described in `README.md` for every included model configuration: Python 3.11.17, torch 2.9.1+cu128, torchvision 0.24.1+cu128 and bundled Ultralytics 8.4.26. `requirements.txt` pins the other direct package versions. The trusted NEU-DET `.pt` file was loaded locally for the export; the retained `.pth` file stores only tensors and metadata. The machine-readable records in `results/` retain their original split identifiers and metric values; GC10-DET checkpoint files are not included.
