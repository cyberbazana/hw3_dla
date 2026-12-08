import torch
from torch import nn

from src.loss.adv_loss import AdvLossDiscriminator, AdvLossGenerator
from src.loss.feature_matching_loss import FeatureMatchingLoss
from src.loss.mel_loss import MelLoss


class GeneratorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.adv_loss = AdvLossGenerator()
        self.mel_loss = MelLoss()
        self.fm_loss = FeatureMatchingLoss()
        self.mel_lambda = 45
        self.fm_lambda = 2

    def forward(
        self,
        spectrogram_fake,
        spectrogram_real,
        msd_pred_fake,
        msd_pred_real,
        mpd_pred_fake,
        mpd_pred_real,
        msd_features_fake,
        msd_features_real,
        mpd_features_fake,
        mpd_features_real,
    ):
        adv_loss = self.adv_loss(
            spectrogram_fake,
            spectrogram_real,
            msd_pred_fake,
            msd_pred_real,
            mpd_pred_fake,
            mpd_pred_real,
        )
        mel_loss = self.mel_loss(spectrogram_fake, spectrogram_real)
        fm_loss = self.fm_loss(
            msd_features_fake, msd_features_real, mpd_features_fake, mpd_features_real
        )
        loss = adv_loss + self.mel_lambda * mel_loss + self.fm_lambda * fm_loss
        return loss, adv_loss, mel_loss, fm_loss


class DiscriminatorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.adv_loss = AdvLossDiscriminator()

    def forward(self, msd_pred_real, msd_pred_fake, mpd_pred_real, mpd_pred_fake):
        adv_loss = self.adv_loss(
            msd_pred_real, msd_pred_fake, mpd_pred_real, mpd_pred_fake
        )
        return adv_loss
