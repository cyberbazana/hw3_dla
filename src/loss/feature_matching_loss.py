import torch
import torch.nn as nn


class FeatureMatchingLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self, msd_features_fake, msd_features_real, mpd_features_fake, mpd_features_real
    ):
        loss = 0.0
        for fake, real in zip(msd_features_fake, msd_features_real):
            for fake_layer, real_layer in zip(fake, real):
                loss += nn.functional.l1_loss(fake_layer.float(), real_layer.detach().float())
        for fake, real in zip(mpd_features_fake, mpd_features_real):
            for fake_layer, real_layer in zip(fake, real):
                loss += nn.functional.l1_loss(fake_layer.float(), real_layer.detach().float())
        return loss
