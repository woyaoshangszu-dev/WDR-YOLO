"""Evaluate an explicitly named split and export unrounded metrics and class-level results."""
import argparse
import csv
from pathlib import Path
from wdr.runtime import ROOT, environment, load_model, resolve_data, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--data', default=str(ROOT / 'configs/data/neudet.yaml'))
    p.add_argument('--split', required=True, choices=('val', 'test'))
    p.add_argument('--device', default='0')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.001, help='Confidence floor for AP evaluation, not figure threshold')
    p.add_argument('--iou', type=float, default=0.7, help='NMS IoU, NOT AP matching IoU')
    p.add_argument('--half', action='store_true')
    p.add_argument('--plots', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/evaluate')
    a = p.parse_args()
    data, data_cfg = resolve_data(a.data)
    model = load_model(a.weights)
    if list(model.names.values()) != list(data_cfg['names'].values() if isinstance(data_cfg['names'], dict) else data_cfg['names']):
        p.error('Checkpoint class names/order do not match the dataset config')
    if a.output.exists(): p.error('Use a fresh --output folder to avoid overwriting evaluations')
    result = model.val(data=data, split=a.split, imgsz=a.imgsz, batch=a.batch, device=a.device,
                       workers=a.workers, conf=a.conf, iou=a.iou, half=a.half, max_det=300,
                       plots=a.plots, verbose=False, project=str(a.output.parent.resolve()),
                       name=a.output.name, exist_ok=False)
    out = Path(result.save_dir)
    record = {'split': a.split, 'weights_file': a.weights.name, 'weights_sha256': sha256(a.weights),
              'dataset_config_sha256': sha256(a.data), 'P_percent': float(result.box.mp)*100,
              'R_percent': float(result.box.mr)*100, 'mAP50_percent': float(result.box.map50)*100,
              'mAP50_95_percent': float(result.box.map)*100, 'imgsz': a.imgsz, 'batch': a.batch,
              'conf_min': a.conf, 'nms_iou': a.iou, 'half': a.half,
              'speed_ms_per_image': result.speed, 'environment': environment(),
              'P_R_definition': 'Operating point of maximum smoothed mean F1, from bundled Ultralytics metrics'}
    write_json(out / 'metrics.json', record)
    with (out / 'per_class.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f); wr.writerow(['class_id', 'class_name', 'P_percent', 'R_percent', 'AP50_percent', 'AP50_95_percent'])
        for i, c in enumerate(result.box.ap_class_index):
            wr.writerow([int(c), result.names[int(c)], float(result.box.p[i])*100, float(result.box.r[i])*100,
                         float(result.box.ap50[i])*100, float(result.box.ap[i])*100])
    print({k: record[k] for k in ('split', 'P_percent', 'R_percent', 'mAP50_percent')})
    print(f'Saved: {out / "metrics.json"}')


if __name__ == '__main__': main()
