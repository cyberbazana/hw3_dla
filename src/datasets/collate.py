import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    if "audio" not in dataset_items[0]:
        return {
            "text": [item["text"] for item in dataset_items],
            "name": [item["name"] for item in dataset_items],
        }

    audio = pad_sequence(
        [item["audio"].squeeze(0) for item in dataset_items],
        batch_first=True,
        padding_value=0.0,
    ).unsqueeze(1)
    spectrograms = [
        item["spectrogram"].squeeze(0).transpose(0, 1) for item in dataset_items
    ]
    spectrogram = pad_sequence(
        spectrograms, batch_first=True, padding_value=-11.5129251
    ).transpose(1, 2)
    return {
        "audio": audio,
        "spectrogram": spectrogram,
        "audio_length": torch.tensor(
            [item["audio"].shape[-1] for item in dataset_items], dtype=torch.long
        ),
        "text": [item.get("text", "") for item in dataset_items],
        "audio_path": [item["audio_path"] for item in dataset_items],
        "spectrogram_length": torch.tensor(
            [item["spectrogram"].shape[-1] for item in dataset_items], dtype=torch.long
        ),
    }
