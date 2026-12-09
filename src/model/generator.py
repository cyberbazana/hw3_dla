import torch
import torch.nn as nn

from src.model.mrf_module import MRFModule


class GeneratorBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, mrf_kernels, mrf_dilations
    ):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=kernel_size // 2,
                padding=(kernel_size - kernel_size // 2) // 2,
            ),
            MRFModule(mrf_kernels, mrf_dilations, channels=out_channels),
        )

    def forward(self, x):
        return self.layers(x)


class Generator(nn.Module):
    def __init__(
        self,
        in_channels=80,
        hidden_dim=128,
        kernels=[16, 16, 4, 4],
        mrf_kernels=[3, 7, 11],
        mrf_dilations=[(1, 1), (3, 1), (5, 1)],
    ):
        super().__init__()
        self.input_conv = nn.Conv1d(in_channels, hidden_dim, kernel_size=7, padding=3)
        self.blocks = nn.ModuleList()
        for i, kernel in enumerate(kernels):
            self.blocks.append(
                GeneratorBlock(
                    hidden_dim // (2**i),
                    hidden_dim // (2 ** (i + 1)),
                    kernel_size=kernel,
                    mrf_kernels=mrf_kernels,
                    mrf_dilations=mrf_dilations,
                )
            )
        self.final_conv = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Conv1d(hidden_dim // (2 ** len(kernels)), 1, kernel_size=7, padding=3),
            nn.Tanh(),
        )
        self.apply(self.init_weights)

    def init_weights(self, m, mean=0.0, std=0.01):
        classname = m.__class__.__name__
        if "Conv" in classname:
            with torch.no_grad():
                if nn.utils.parametrize.is_parametrized(m, "weight"):
                    m.weight = torch.empty_like(m.weight).normal_(mean, std)
                else:
                    nn.init.normal_(m.weight.data, mean, std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias.data)

    def forward(self, x):
        # input [B, in_channels, T]
        x = self.input_conv(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_conv(x)
        # output [B, 1, T]
        return x
