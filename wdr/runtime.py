"""Select the bundled implementation and load portable state-dict checkpoints."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor'
sys.path.insert(0, str(VENDOR))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')


def initialize():
    import ultralytics
    if not Path(ultralytics.__file__).resolve().is_relative_to(VENDOR):
        raise RuntimeError('Wrong Ultralytics package. Start a new process using these scripts.')
    ultralytics.settings.update({'sync': False})
    return ultralytics


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def resolve_data(path):
    """Resolve the data root relative to its YAML, rather than a machine-wide setting."""
    import yaml
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    root = Path(cfg.get('path', '.'))
    if not root.is_absolute(): root = path.parent / root
    root = root.resolve()
    cfg['path'] = str(root)
    for split in ('train', 'val', 'test'):
        if split not in cfg: raise ValueError(f'Missing explicit {split} split in {path}')
        values = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
        resolved = []
        for v in values:
            p = Path(v)
            if not p.is_absolute(): p = root / p
            if not p.exists(): raise FileNotFoundError(f'Missing {split}: {p}. See prepare_data.py.')
            resolved.append(str(p.resolve()))
        cfg[split] = resolved if isinstance(cfg[split], list) else resolved[0]
    # Reject accidentally identical split locations, even when their spelling differs.
    locations = [json.dumps(cfg[s], sort_keys=True) for s in ('train', 'val', 'test')]
    if len(set(locations)) != 3: raise ValueError('train, val and test must use distinct locations')
    out = ROOT / '.cache/data' / (hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16] + '.yaml')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return str(out), cfg


def load_model(weights):
    """Our .pth contains tensors/basic types; .pt is a trusted Ultralytics checkpoint."""
    initialize()
    import torch
    from ultralytics import YOLO
    weights = Path(weights).resolve()
    if not weights.is_file(): raise FileNotFoundError(weights)
    if weights.suffix.lower() == '.pth':
        payload = torch.load(weights, map_location='cpu', weights_only=True)
        if payload.get('format') != 'wdr-state-dict-v1': raise ValueError('Unsupported .pth format')
        config = ROOT / payload['config']
        if not config.resolve().is_relative_to(ROOT): raise ValueError('Checkpoint config outside repository')
        model = YOLO(str(config))
        model.model.load_state_dict(payload['state_dict'], strict=True)
        model.model.names = payload['names']
        model.model.args.update(payload.get('model_args', {}))
        return model
    return YOLO(str(weights))


def environment():
    import platform
    import torch
    import torchvision
    u = initialize()
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'cuda_runtime': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'ultralytics': u.__version__}


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
