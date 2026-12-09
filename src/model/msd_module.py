import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class MSD_discriminator(nn.Module):
    def __init__(self, is_first):
        super().__init__()
        norm = spectral_norm if is_first else weight_norm

        self.convs = nn.ModuleList(
            [
                norm(nn.Conv1d(1, 16, kernel_size=15, padding=7)),
                norm(nn.Conv1d(16, 64, kernel_size=41, stride=4, padding=20, groups=4)),
                norm(
                    nn.Conv1d(64, 256, kernel_size=41, stride=4, padding=20, groups=16)
                ),
                norm(
                    nn.Conv1d(
                        256, 1024, kernel_size=41, stride=4, padding=20, groups=64
                    )
                ),
                norm(
                    nn.Conv1d(
                        1024, 1024, kernel_size=41, stride=4, padding=20, groups=256
                    )
                ),
                norm(nn.Conv1d(1024, 1024, kernel_size=5, padding=2)),
            ]
        )
        self.final_conv = norm(nn.Conv1d(1024, 1, kernel_size=3, padding=1))

    def forward(self, x):
        # input [B, 1, T]
        features = []
        for conv in self.convs:
            x = conv(x)
            x = nn.functional.leaky_relu(x, 0.1)
            features.append(x)
        final = self.final_conv(x)
        features.append(final)
        return final, features


class MSDModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                MSD_discriminator(is_first=True),
                MSD_discriminator(is_first=False),
                MSD_discriminator(is_first=False),
            ]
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

    def forward(self, predict, real):
        # input [B, 1, T], [B, 1, T]
        res_real = []
        res_predict = []
        features_real = []
        features_predict = []
        for i, discriminator in enumerate(self.discriminators):
            if i != 0:
                predict = nn.functional.adaptive_avg_pool1d(
                    predict, predict.shape[-1] // 2
                )
                real = nn.functional.adaptive_avg_pool1d(real, real.shape[-1] // 2)
            res_predict_i, features_predict_i = discriminator(predict)
            res_predict.append(res_predict_i)
            features_predict.append(features_predict_i)

            res_real_i, features_real_i = discriminator(real)
            res_real.append(res_real_i)
            features_real.append(features_real_i)
        return res_predict, features_predict, res_real, features_real
