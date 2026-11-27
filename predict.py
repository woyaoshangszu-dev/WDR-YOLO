"""Export detection images and YOLO prediction labels using explicit NMS settings."""
import argparse
from pathlib import Path
from wdr.runtime import ROOT, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.7)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/predict')
    a = p.parse_args()
    if a.output.exists(): p.error('Use a fresh output folder')
    model = load_model(a.weights)
    for _ in model.predict(source=a.source, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                           device=a.device, stream=True, save=True, save_txt=True, save_conf=True,
                           project=str(a.output.parent.resolve()), name=a.output.name, exist_ok=False):
        pass


if __name__ == '__main__': main()
