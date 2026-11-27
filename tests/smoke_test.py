"""CPU checks of topology, Haar reconstruction, gradients and deployment fusion; no dataset needed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdr.runtime import ROOT, initialize


def main():
    initialize()
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.modules.wtconv_residual import HaarWTConv2d, HaarWTConv2dMultiLevel
    torch.set_num_threads(2)
    torch.manual_seed(0)
    # The four Haar bands are packed per input channel, not four global contiguous blocks.
    wt = HaarWTConv2d(8)
    x = torch.randn(2, 8, 15, 17)
    padded = F.pad(x, (0, 1, 0, 1))
    bands = F.conv2d(padded, wt.filters, stride=2, groups=8)
    reconstructed = F.conv_transpose2d(bands, wt.filters, stride=2, groups=8)[..., :15, :17]
    torch.testing.assert_close(x, reconstructed, atol=1e-6, rtol=1e-5)
    for levels in (2, 3, 4):
        module = HaarWTConv2dMultiLevel(8, levels)
        y = module(x); assert y.shape == x.shape
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    for cfg in sorted((ROOT / 'configs/models').glob('*.yaml')):
        model = YOLO(str(cfg)).model.cpu().float()
        if cfg.stem.startswith('wdr_yolov8'):
            layers = model.model
            assert [i for i,m in enumerate(layers) if type(m).__name__ == 'C2f_WTConvResidual'] == [4,6]
            assert [i for i,m in enumerate(layers) if type(m).__name__ == 'C2f_DWR'] == [12,15,18,21]
            assert type(layers[-1]).__name__ == 'RepDetectReg'
            assert [block[0].bn is not None for block in layers[-1].cv2] == [True,False,False]
            model.args = get_cfg(overrides=model.args)
            batch = {'img': torch.rand(2,3,64,64), 'batch_idx': torch.tensor([0.,1.]),
                     'cls': torch.tensor([[0.],[1.]]), 'bboxes': torch.tensor([[.5,.5,.2,.2],[.4,.4,.3,.3]])}
            loss, _ = model.train()(batch)
            assert torch.isfinite(loss).all(); loss.sum().backward()
            for name, parameter in model.named_parameters():
                if '.wt.' in name or name.endswith('.alpha'):
                    assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        model.eval()
        image = torch.rand(1,3,64,64)
        with torch.no_grad():
            before = model(image)[0]
            model.fuse(verbose=False)
            after = model(image)[0]
        torch.testing.assert_close(before, after, atol=2e-4, rtol=2e-4)
        assert torch.isfinite(after).all()
        print(f'PASS {cfg.stem}: forward/fusion')
    print('PASS Haar reconstruction, odd dimensions, multilevel gradients, WDR loss/backward and all model configs')


if __name__ == '__main__': main()
