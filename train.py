"""Train one explicit configuration; validation selects checkpoints, never the test set."""
import argparse
from pathlib import Path
from wdr.runtime import ROOT, environment, initialize, resolve_data, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=str(ROOT / 'configs/models/wdr_yolov8_neudet.yaml'))
    p.add_argument('--data', default=str(ROOT / 'configs/data/neudet.yaml'))
    p.add_argument('--config', default=str(ROOT / 'configs/training/standard.yaml'))
    p.add_argument('--pretrained', type=Path, help='Local YOLOv8n pretrained .pt; no implicit download')
    p.add_argument('--scratch', action='store_true', help='Different experiment: train without pretrained weights')
    p.add_argument('--resume', type=Path, help='Interrupted native last.pt, not a finalized best checkpoint')
    p.add_argument('--device', default='0')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch', type=int)
    p.add_argument('--project', type=Path, default=ROOT / 'runs/train')
    p.add_argument('--name', default='wdr_yolov8')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    initialize()
    import yaml
    from ultralytics import YOLO
    if a.resume:
        if a.scratch or a.pretrained: p.error('--resume cannot be combined with --scratch/--pretrained')
        if not a.resume.is_file(): p.error('Resume checkpoint not found')
        import torch
        ckpt = torch.load(a.resume, map_location='cpu', weights_only=False)
        if ckpt.get('epoch', -1) < 0 or ckpt.get('optimizer') is None:
            p.error('This checkpoint was finalized; optimizer/epoch cannot support exact resume. Do not forge its epoch.')
        if a.dry_run:
            print(f'Resume from {a.resume}, completed epoch index {ckpt["epoch"]}'); return
        YOLO(str(a.resume.resolve())).train(resume=True, device=a.device, workers=a.workers)
        return
    if a.scratch and a.pretrained: p.error('Choose pretrained initialization or --scratch')
    if not a.scratch and (a.pretrained is None or not a.pretrained.is_file()):
        p.error('Supply --pretrained /path/to/yolov8n.pt, or explicitly use --scratch')
    cfg = yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
    data, _ = resolve_data(a.data)
    cfg.update(data=data, device=a.device, workers=a.workers, project=str(a.project.resolve()), name=a.name,
               exist_ok=False, val=True, split='val')
    if a.epochs is not None: cfg['epochs'] = a.epochs
    if a.batch is not None: cfg['batch'] = a.batch
    run = a.project / a.name
    if run.exists(): p.error(f'Output already exists: {run}; use --resume or a new --name')
    if a.dry_run:
        print(yaml.safe_dump({'model': a.model, 'settings': cfg}, sort_keys=False)); return
    model = YOLO(a.model)
    if not a.scratch: model.load(str(a.pretrained.resolve()))
    model.train(**cfg)
    write_json(Path(model.trainer.save_dir) / 'release_environment.json', environment())
    print(f'Training complete. Evaluate weights/best.pt with evaluate.py --split test.')


if __name__ == '__main__': main()
