import torch
import torch.nn as nn


class HiFiGAN(nn.Module):
    def __init__(self, generator, mpd_module, msd_module):
        super().__init__()
        self.generator = generator
        self.mpd_module = mpd_module
        self.msd_module = msd_module

    def forward(self, spectrogram):
        return self.generator(spectrogram)

    def discriminate(self, predict, real):
        outputs = {}
        for name, discriminator in (("msd", self.msd_module), ("mpd", self.mpd_module)):
            values = discriminator(predict, real)
            for key, value in zip(
                ("pred", "features_pred", "real", "features_real"), values
            ):
                outputs[f"{name}_{key}"] = value
        return outputs

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
