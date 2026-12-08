import torch
import torch.nn as nn


class MelLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, spectrogram_fake, spectrogram_real):
        return nn.functional.l1_loss(spectrogram_fake, spectrogram_real)
