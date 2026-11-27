# Public file naming and original implementation mapping

| Original role/file | Public entry/config |
|---|---|
| `run_dwr_neck_ablation.py` final-model training | `train.py` + `configs/models/wdr_yolov8_neudet.yaml` |
| `run_gc10det_full_model.py` | `train.py` + `configs/models/wdr_yolov8_gc10det.yaml` |
| `run_gc10det_baseline.py` | `train.py` + `configs/models/yolov8n_gc10det.yaml` |
| `run_attention_position_ablation.py` | `train.py` + attention/placement YAMLs |
| `run_wtconv_level_ablation.py` corrected v2 | `train.py` + `wtconv_level{2,3,4}_p3p4.yaml` |
| `yolov8n_wtconv_dwr_neck_repdetectreg.yaml` | `configs/models/wdr_yolov8_neudet.yaml` |
| `best.pt` from final NEU run | `checkpoints/wdr_yolov8_neudet.pth` (tensor-only export) |
| evaluation embedded in several runners | `evaluate.py` |
| image prediction scripts | `predict.py` |
| timing snippets | `benchmark.py` (explicit new timing scope) |

The public scripts are portable wrappers, not byte-for-byte copies of the old runners. The modules performing the model computations remain in:

- `vendor/ultralytics/nn/modules/wtconv_residual.py`
- `vendor/ultralytics/nn/modules/c2f_dwr.py`
- `vendor/ultralytics/nn/modules/rep_detect_reg.py`

Those original module/class names are deliberately retained to support loading trusted historical native `.pt` checkpoints. Renaming them without a migration would break pickle imports. Model YAML filenames, top-level scripts and exported weight filenames are standardized to WDR-YOLOv8.

`vendor/ultralytics/nn/tasks.py` keeps the relevant parser registrations; unrelated experimental branches were removed, and explicit YAML `scale` takes precedence over filename inference for renamed configs. The loss, metrics, custom module computations and checkpoint source tensors are preserved. `docs/vendor_audit.json` records the retained modules and source hashes.
