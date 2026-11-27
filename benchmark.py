"""Measure synchronized model-forward speed; it is not end-to-end or historical paper FPS."""
import argparse
import time
from pathlib import Path
from wdr.runtime import ROOT, environment, load_model, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--half', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/benchmark.json')
    a = p.parse_args()
    if a.warmup < 1 or a.iterations < 1 or a.batch < 1: p.error('Counts must be positive')
    if a.output.exists(): p.error('Output exists; use a new path')
    import torch
    model = load_model(a.weights).model.eval().float()
    from ultralytics.utils.torch_utils import get_flops, select_device
    device = select_device(a.device)
    if a.half and device.type != 'cuda': p.error('--half requires CUDA')
    parameters_unfused = sum(p.numel() for p in model.parameters())
    model.fuse(verbose=False)
    parameters_fused = sum(p.numel() for p in model.parameters())
    flops = get_flops(model, imgsz=a.imgsz)
    model.to(device)
    if a.half: model.half()
    x = torch.zeros(a.batch, 3, a.imgsz, a.imgsz, device=device, dtype=torch.float16 if a.half else torch.float32)
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize(device)
    with torch.inference_mode():
        for _ in range(a.warmup): model(x)
        sync(); start = time.perf_counter()
        for _ in range(a.iterations): model(x)
        sync(); seconds = time.perf_counter() - start
    result = {'scope': 'fused_model_forward_only; excludes preprocessing, NMS and disk I/O',
              'images_per_second': a.batch * a.iterations / seconds,
              'latency_ms_per_batch': seconds * 1000 / a.iterations,
              'parameters_unfused': parameters_unfused, 'parameters_fused': parameters_fused,
              'estimated_gflops': flops, 'flops_caveat': 'Profiler may omit functional Haar transforms and elementwise operations',
              'batch': a.batch, 'imgsz': a.imgsz, 'half': a.half, 'warmup': a.warmup,
              'iterations': a.iterations, 'environment': environment()}
    write_json(a.output, result); print(result)


if __name__ == '__main__': main()
