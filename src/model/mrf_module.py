import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation=[(1, 1), (3, 1), (5, 1)]):
        super().__init__()
        self.blocks = nn.ModuleList()
        for d in dilation:
            layers = []
            for d_ in d:
                layers.append(nn.LeakyReLU(0.1))
                layers.append(
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size=kernel_size,
                            padding=(kernel_size - 1) * d_ // 2,
                            dilation=d_,
                        )
                    )
                )

            self.blocks.append(nn.Sequential(*layers))

    def forward(self, x):
        # input [B, С, T]
        for block in self.blocks:
            x = block(x) + x
        return x


class MRFModule(nn.Module):
    def __init__(self, kernels, dilations, channels=128):
        super().__init__()
        self.resblocks = nn.ModuleList(
            [ResBlock(channels, k, dilations) for k in kernels]
        )

    def forward(self, x):
        # input [B, С, T]
        res = 0
        for resblock in self.resblocks:
            res += resblock(x)
        return res / len(self.resblocks)
