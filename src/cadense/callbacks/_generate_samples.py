import lightning
import pandas as pd
import torch
from lightning.pytorch.utilities import rank_zero_only

from cadense import MPAnnT
from cadense.utils import project_protein_bbt_to_zero_com


class GenerateSamples(lightning.Callback):
    def __init__(
        self, sampler, every_n_epochs: int = 10, wait_n_epochs: int = 10, return_full_trajectory: bool = False
    ):
        self.sampler = sampler
        self.every_n_epochs = every_n_epochs
        self.wait_n_epochs = wait_n_epochs
        self.return_full_trajectory = return_full_trajectory

    def setup(self, trainer, estimator, stage):
        self.sampler = self.sampler(dynamics=estimator.dynamics, score_estimator=estimator)

    def on_validation_batch_end(self, trainer, estimator, outputs, batch: MPAnnT, batch_idx):
        if trainer.current_epoch > self.wait_n_epochs and trainer.current_epoch % self.every_n_epochs == 0:
            batch.mp = batch.mp.clone()
            with torch.no_grad():
                batch.mp.p = project_protein_bbt_to_zero_com(
                    batch.mp.p, recompute_group_com=True
                )  # FIXME is this necessary

                verbose = rank_zero_only.rank == 0

                self.sampler.dynamics.set_modeling_task(batch.mp.task, batch.mp.p)
                sample, sample_meta = self.sampler.sample(
                    batch.mp.p,
                    batch.mp.aux,
                    batch.mp.task,
                    batch.mp.masked_full_sequences_given_design_task(),
                    zero_out_input_batch=False,
                    verbose=verbose,
                    return_full_trajectory=self.return_full_trajectory,
                )

                for callback in trainer.callbacks:
                    method = getattr(callback, "on_after_sample_batch", None)
                    if method is None:
                        continue
                    if callable(method):
                        method(
                            fabric=trainer,
                            sampler=self.sampler,
                            sample=sample,
                            sample_meta=sample_meta,
                            batch=batch,
                            batch_idx=batch_idx,
                        )

    def on_validation_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        if trainer.current_epoch > self.wait_n_epochs and trainer.current_epoch % self.every_n_epochs == 0:
            metrics = [c.metrics for c in trainer.callbacks if hasattr(c, "metrics")]

            if metrics:
                df = pd.concat(metrics, axis=1)
                df = df.loc[:, ~df.columns.duplicated()].copy()
                if isinstance(trainer.logger, lightning.pytorch.loggers.WandbLogger):
                    trainer.logger.log_table("sample_metric_table", dataframe=df)
            # FIXME Also log this if another logger is used?

    def on_validation_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        for c in trainer.callbacks:
            if hasattr(c, "metrics"):
                c.rows = []
