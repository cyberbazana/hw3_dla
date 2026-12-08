import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class MPD_discriminator(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(1, 64, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0))
                ),
                weight_norm(
                    nn.Conv2d(
                        64, 128, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)
                    )
                ),
                weight_norm(
                    nn.Conv2d(
                        128, 256, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)
                    )
                ),
                weight_norm(
                    nn.Conv2d(
                        256, 512, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)
                    )
                ),
                weight_norm(
                    nn.Conv2d(
                        512, 1024, kernel_size=(5, 1), stride=(1, 1), padding=(2, 0)
                    )
                ),
            ]
        )
        self.final_conv = weight_norm(
            nn.Conv2d(1024, 1, kernel_size=(3, 1), padding=(1, 0))
        )

    def forward(self, x):
        # input [B, 1, T]
        features = []
        B, _, T = x.shape
        if T % self.p != 0:
            x = nn.functional.pad(x, (0, self.p - (T % self.p)), mode="reflect")
        x = x.view(B, 1, x.shape[-1] // self.p, self.p)
        for conv in self.convs:
            x = conv(x)
            x = nn.functional.leaky_relu(x, 0.1)
            features.append(x)
        final = self.final_conv(x)
        features.append(final)
        return final, features


class MPDModule(nn.Module):
    def __init__(self, p=[2, 3, 5, 7, 11]):
        super().__init__()
        self.discriminators = nn.ModuleList([MPD_discriminator(p_i) for p_i in p])

    def forward(self, predict, real):
        # input [B, 1, T], [B, 1, T]
        res_real = []
        res_predict = []
        features_real = []
        features_predict = []
        for i, discriminator in enumerate(self.discriminators):
            res_predict_i, features_predict_i = discriminator(predict)
            res_predict.append(res_predict_i)
            features_predict.append(features_predict_i)

            res_real_i, features_real_i = discriminator(real)
            res_real.append(res_real_i)
            features_real.append(features_real_i)
        return res_predict, features_predict, res_real, features_real
