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
