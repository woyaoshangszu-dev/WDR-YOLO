# Dataset files are not redistributed

Obtain NEU-DET and GC10-DET from their respective dataset providers and prepare YOLO detection labels.
Use `prepare_data.py` with the recorded file/hash manifests to reproduce the existing partitions.
The GC10-DET experiments here use a 2,291-image subset, not the complete original dataset.
The extra label without a corresponding image in the historical GC10 test folder is not copied.

Default layout: `data/neudet/{train,val,test}/{images,labels}` and likewise for `gc10det`.
Dataset `path` entries in `configs/data/*.yaml` resolve relative to the YAML file when using this release's scripts.
Do not commit dataset images or your absolute local paths.
