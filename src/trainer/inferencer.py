import re
from pathlib import Path

import soundfile as sf
import torch
from tqdm.auto import tqdm
from src.utils.init_utils import set_random_seed
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        self.t2m_model = None
        self.mode = self.cfg_trainer.get("mode", "synthesize")

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path

        # define metrics
        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))
        self.is_amp = self.cfg_trainer.get("is_amp", True)

        if self.mode == "synthesize":
            if self.t2m_model is None:
                self.t2m_model = torch.hub.load(
                    "NVIDIA/DeepLearningExamples:torchhub",
                    "nvidia_tacotron2",
                    model_math="fp16",
                    pretrained=False,
                    trust_repo=True,
                )
                checkpoint = torch.hub.load_state_dict_from_url(
                    "https://api.ngc.nvidia.com/v2/models/nvidia/tacotron2_pyt_ckpt_amp/versions/19.09.0/files/nvidia_tacotron2pyt_fp16_20190427",
                    map_location="cpu",
                    weights_only=False,
                )
                state_dict = {
                    key.replace("module.", ""): value
                    for key, value in checkpoint["state_dict"].items()
                }
                self.t2m_model.load_state_dict(state_dict)
            self.t2m_model.to(self.device).eval()
            self.t2m_model.decoder.max_decoder_steps = 4000
            self.utils = torch.hub.load(
                "NVIDIA/DeepLearningExamples:torchhub",
                "nvidia_tts_utils",
                trust_repo=True,
            )

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, metrics, part):
        """
        Run batch through the model, compute metrics, and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and current partition.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
            part (str): name of the partition. Used to define proper saving
                directory.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        if self.mode == "resynthesize":
            batch = self.move_batch_to_device(batch)
            batch = self.transform_batch(batch)
        preds = []
        for i, text in enumerate(batch["text"]):
            if self.mode == "resynthesize":
                spectrogram = batch["spectrogram"][
                    i : i + 1, :, : int(batch["spectrogram_length"][i])
                ]
                length = int(batch["audio_length"][i])
            else:
                set_random_seed(self.cfg_trainer.seed)
                spectrogram = self.text2mel(text)
                length = None
            with torch.autocast(
                device_type=torch.device(self.device).type,
                dtype=torch.float16,
                enabled=self.is_amp,
            ):
                pred = self.model(spectrogram).float()
            if length is not None:
                pred = pred[..., :length]
            if metrics is not None:
                for met in self.metrics["inference"]:
                    metrics.update(
                        met.name, met(audio_pred=pred, audio_length=[pred.shape[-1]])
                    )
            if self.save_path is not None:
                output_id = (
                    batch["name"][i]
                    if "name" in batch
                    else Path(batch["audio_path"][i]).stem
                )
                output_dir = self.save_path / part
                sf.write(
                    output_dir / f"{output_id}.wav",
                    pred.reshape(-1).cpu().numpy(),
                    22050,
                )
            preds.append(pred)
        batch.update(audio_preds=preds)
        return batch

    def text2mel(self, text):
        seq, lens = self.utils.prepare_input_sequence([text], cpu_run=True)
        mel, _, _ = self.t2m_model.infer(seq.to(self.device), lens.to(self.device))
        return mel.float()

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()
        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()

        # create Save dir
        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        return (
            self.evaluation_metrics.result()
            if self.evaluation_metrics is not None
            else {}
        )
