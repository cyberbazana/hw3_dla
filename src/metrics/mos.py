import torch
import torchaudio
from wvmos import get_wvmos

from src.metrics.base_metric import BaseMetric


class MOSMetric(BaseMetric):
    def __init__(self, name="MOS"):
        super().__init__(name)
        self.device = torch.device("cuda")
        self.sample_rate = 22050
        self.model = get_wvmos(cuda=False).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, audio_pred, audio_length, **batch):
        scores = []
        for audio, length in zip(audio_pred, audio_length):
            audio = audio.detach().float().cpu().reshape(-1)[: int(length)]
            audio = torchaudio.functional.resample(audio, self.sample_rate, 16000)
            values = self.model.processor(
                audio.numpy(), sampling_rate=16000, return_tensors="pt"
            ).input_values.to(self.device)
            with torch.autocast("cuda", dtype=torch.float16):
                score = self.model(values)
            scores.append(score.float().mean().item())
        return sum(scores) / len(scores)
