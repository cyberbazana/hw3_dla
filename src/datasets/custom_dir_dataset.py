from pathlib import Path

import soundfile as sf
from torch.utils.data import Dataset

from src.datasets.base_dataset import BaseDataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir, audio_dir=None, instance_transforms=None):
        self.data_dir = Path(data_dir)
        self.files = sorted((self.data_dir / "transcriptions").glob("*.txt"))
        self.audio_dataset = None
        if audio_dir is not None:
            index = []
            for path in self.files:
                audio_path = Path(audio_dir) / f"{path.stem}.wav"
                index.append(
                    {
                        "audio_path": str(audio_path),
                        "audio_len": sf.info(str(audio_path)).duration,
                        "text": path.read_text(encoding="utf-8").strip(),
                    }
                )
            self.audio_dataset = BaseDataset(
                index, instance_transforms=instance_transforms
            )

    def __getitem__(self, index):
        if self.audio_dataset is not None:
            return self.audio_dataset[index]
        path = self.files[index]
        return {"name": path.stem, "text": path.read_text(encoding="utf-8").strip()}

    def __len__(self):
        return len(self.files)
