import csv
import json
import random
from pathlib import Path

import soundfile as sf

from src.datasets.base_dataset import BaseDataset


class LJSpeech(BaseDataset):
    def __init__(self, data_dir, part="train", val_size=300, *args, **kwargs):
        self._data_dir = Path(data_dir)
        self.part = part
        self.val_size = val_size
        index = self._get_or_load_index()
        super().__init__(index, *args, **kwargs)

    def _get_or_load_index(self):
        index_path = self._data_dir / f"{self.part}_index.json"
        if index_path.exists():
            with index_path.open() as f:
                index = json.load(f)
        else:
            index = self._create_index()
            rng = random.Random(42)
            rng.shuffle(index)
            val_index = index[: self.val_size]
            train_index = index[self.val_size :]
            with (self._data_dir / "train_index.json").open("w") as f:
                json.dump(train_index, f, indent=2)
            with (self._data_dir / "val_index.json").open("w") as f:
                json.dump(val_index, f, indent=2)
            index = train_index if self.part == "train" else val_index
        return index

    def _create_index(self):
        index = []
        with open(self._data_dir / "metadata.csv", "r", encoding="utf-8") as csv_file:
            csv_file_reader = csv.reader(csv_file, delimiter="|", quotechar="|")
            for row in csv_file_reader:
                file_id = row[0]
                text = row[2]
                path = str(self._data_dir / "wavs" / f"{file_id}.wav")
                sf_info = sf.info(str(path))
                index.append(
                    {
                        "audio_path": path,
                        "audio_len": sf_info.frames / sf_info.samplerate,
                        "text": text,
                    }
                )
        return index
