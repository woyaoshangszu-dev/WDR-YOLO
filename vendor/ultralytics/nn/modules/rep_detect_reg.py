"""YOLOv8 detection head with a RepConv in the box regression branch only."""

import copy

import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, RepConv
from ultralytics.nn.modules.head import Detect


class RepDetectReg(Detect):
    """Replace only the first box tower convolution, preserving the original class tower."""

    def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
        super().__init__(nc, reg_max, end2end, ch)
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        self.cv2 = nn.ModuleList(
            nn.Sequential(RepConv(x, c2, 3, 1, bn=True), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1))
            for x in ch
        )
        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
