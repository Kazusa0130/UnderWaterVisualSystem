"""Small PyTorch equivalents of the MMCV base APIs used by official SCTNet speed code."""

import torch.nn as nn
import torch.nn.functional as functional


Conv2d = nn.Conv2d
constant_init = lambda tensor, val: nn.init.constant_(tensor, val)
trunc_normal_init = nn.init.trunc_normal_
normal_init = nn.init.normal_


def kaiming_init(tensor):
    return nn.init.kaiming_normal_(tensor, mode="fan_out", nonlinearity="relu")


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()


class BaseDecodeHead(nn.Module):
    def __init__(self, in_channels, channels, num_classes, in_index=0,
                 dropout_ratio=0, align_corners=False, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.in_index = in_index
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio else nn.Identity()

    def _transform_inputs(self, inputs):
        return inputs[self.in_index]

    def cls_seg(self, inputs):
        return self.conv_seg(self.dropout(inputs))


def resize(input, size, mode="bilinear", **kwargs):
    return functional.interpolate(input, size=size, mode=mode, **kwargs)
