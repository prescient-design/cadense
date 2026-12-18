import time

import lightning.pytorch as pl
import torch
from lightning.pytorch.utilities import rank_zero_only


class Timing(pl.Callback):
    def __init__(self):
        super().__init__()
        # Initialize here so resume-from-checkpoint (which skips on_train_epoch_start
        # when resuming mid-epoch) doesn't AttributeError on the first batch end.
        self.train_epoch_start_steps = 0
        self.train_epoch_batch_times = []
        self.train_batch_start_time = time.perf_counter()

    @rank_zero_only
    def on_train_start(self, trainer, pl_module):
        if isinstance(trainer.logger, pl.loggers.WandbLogger):
            trainer.logger.experiment.config.update({"world_size": trainer.world_size})

    def on_train_epoch_start(self, trainer, pl_module):
        self.train_epoch_start_steps = trainer.global_step
        self.train_epoch_batch_times = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.train_batch_start_time = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        elapsed = time.perf_counter() - self.train_batch_start_time
        self.train_epoch_batch_times.append(elapsed)
        pl_module.log("train_batch_elapsed", elapsed, on_step=True, on_epoch=True, sync_dist=False, batch_size=1)

    def on_train_epoch_end(self, trainer, pl_module):
        if not self.train_epoch_batch_times:
            # Can happen if the epoch was entered only briefly on resume.
            return
        seconds_per_batch = torch.tensor(self.train_epoch_batch_times, device=pl_module.device).mean()
        batches_per_second = 1 / seconds_per_batch

        pl_module.log("batches_per_second", batches_per_second, on_epoch=True, sync_dist=True)
