from pathlib import Path

import torch

from src.logger.utils import plot_spectrogram
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def __init__(self, *args, mel, **kwargs):
        super().__init__(*args, **kwargs)
        self.mel = mel.to(self.device)
        self.discriminators = (self.model.msd_module, self.model.mpd_module)

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            for optimizer in self.optimizer.values():
                optimizer.zero_grad()
        real = batch["audio"]
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=self.amp,
        ):
            preds = self.model(batch["spectrogram"])
            if self.is_train:
                outputs = self.model.discriminate(preds.detach(), real)

        if not self.is_train:
            mel_pred = self.mel.get_cut_mel(preds.float())
            mel_loss = self.criterion["generator"].mel_loss(
                mel_pred, batch["spectrogram"].float()
            )
            batch.update(
                audio_pred=preds.float(),
                spectrogram_pred=mel_pred,
                mel_loss=mel_loss,
            )
            metrics.update("mel_loss", mel_loss.item(), n=len(preds))
            for met in metric_funcs:
                metrics.update(met.name, met(**batch), n=len(preds))
            return batch

        loss_discriminator = self.criterion["discriminator"](
            outputs["msd_real"],
            outputs["msd_pred"],
            outputs["mpd_real"],
            outputs["mpd_pred"],
        )

        grad_discriminator = self._optimizer_step(
            "discriminator_optimizer", loss_discriminator
        )
        self.optimizer["discriminator_optimizer"].zero_grad()
        del outputs
        for discriminator in self.discriminators:
            discriminator.requires_grad_(False).eval()
        with torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=torch.float16,
            enabled=self.amp,
        ):
            outputs = self.model.discriminate(preds, real)
        mel_pred = self.mel.get_cut_mel(preds)
        loss_generator, adv_loss, mel_loss, fm_loss = self.criterion["generator"](
            mel_pred,
            batch["spectrogram"].float(),
            outputs["msd_pred"],
            outputs["msd_real"],
            outputs["mpd_pred"],
            outputs["mpd_real"],
            outputs["msd_features_pred"],
            outputs["msd_features_real"],
            outputs["mpd_features_pred"],
            outputs["mpd_features_real"],
        )
        grad_generator = self._optimizer_step("generator_optimizer", loss_generator)
        for discriminator in self.discriminators:
            discriminator.requires_grad_(True).train()
        metrics.update("grad_norm_generator", grad_generator)
        metrics.update("grad_norm_discriminator", grad_discriminator)

        batch.update(
            audio_pred=preds.detach().float(),
            spectrogram_pred=mel_pred.detach().float(),
            loss_generator=loss_generator.detach().float(),
            adv_loss=adv_loss.detach().float(),
            mel_loss=mel_loss.detach().float(),
            fm_loss=fm_loss.detach().float(),
            loss_discriminator=loss_discriminator.detach().float(),
        )
        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch), n=len(preds))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train", examples_to_log=1):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            self.log_predictions(
                **batch,
                examples_to_log=self.cfg_trainer.get("train_audio_examples", 1),
                audio_only=True,
            )
        else:
            # Log Stuff
            self.log_predictions(**batch, examples_to_log=examples_to_log)

    def log_spectrogram(self, spectrogram, **batch):
        spectrogram_for_plot = spectrogram[0].detach().cpu()
        image = plot_spectrogram(spectrogram_for_plot)
        self.writer.add_image("spectrogram", image)

    def log_predictions(
        self,
        audio,
        audio_pred,
        audio_length,
        audio_path,
        text,
        spectrogram,
        spectrogram_pred,
        spectrogram_length,
        examples_to_log=1,
        audio_only=False,
        **batch,
    ):
        for i in range(min(len(audio), examples_to_log)):
            name = f"sample_{i}" if audio_only else Path(audio_path[i]).stem
            length = int(audio_length[i])
            self.writer.add_audio(
                f"{name}/real", audio[i, :, :length], self.mel.config.sr
            )
            self.writer.add_audio(
                f"{name}/generated", audio_pred[i, :, :length], self.mel.config.sr
            )
            if audio_only:
                continue
            self.writer.add_text(f"{name}/text", f"{name}: {text[i]}")
            pred_mel = spectrogram_pred[i].detach().float().cpu()
            real_mel = spectrogram[i].detach().float().cpu()

            vmin = min(real_mel.min().item(), pred_mel.min().item())
            vmax = max(real_mel.max().item(), pred_mel.max().item())
            self.writer.add_image(
                f"{name}/generated_mel",
                plot_spectrogram(pred_mel, "generated mel", vmin, vmax),
            )
            self.writer.add_image(
                f"{name}/real_mel", plot_spectrogram(real_mel, "real mel", vmin, vmax)
            )
