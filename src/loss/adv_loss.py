import torch
import torch.nn as nn


class AdvLossGenerator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, msd_pred_fake, mpd_pred_fake):
        loss = 0.0
        for pred in msd_pred_fake:
            loss += torch.mean((pred.float() - 1) ** 2)
        for pred in mpd_pred_fake:
            loss += torch.mean((pred.float() - 1) ** 2)
        return loss


class AdvLossDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, msd_pred_real, msd_pred_fake, mpd_pred_real, mpd_pred_fake):
        loss = 0.0
        for pred in msd_pred_real:
            loss += torch.mean((pred.float() - 1) ** 2)
        for pred in msd_pred_fake:
            loss += torch.mean(pred.float()**2)
        for pred in mpd_pred_real:
            loss += torch.mean((pred.float() - 1) ** 2)
        for pred in mpd_pred_fake:
            loss += torch.mean(pred.float()**2)
        return loss
