import itertools

import einops
import lightning.pytorch as pl
import optree
import torch

from cadense.metrics import DictMean


class PerTimestepLoss(pl.Callback):
    def __init__(self, bins: int = 5):
        self.bins = bins
        self.train_metric = None
        self.val_metric = None

        self.boundaries = torch.linspace(0.0, 1.0, self.bins)
        self.labels = [
            "timestep_{:0.2f}_{:0.2f}".format(x, y) for x, y in zip(self.boundaries[:-1], self.boundaries[1:])
        ]

    def _on_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, stage: str):
        losses = outputs["losses"]
        paths, leaves, _ = optree.tree_flatten_with_path(losses)

        metric = getattr(self, f"{stage}_metric")

        aux_out = outputs["aux_out"]
        timesteps = aux_out["timesteps"]

        if metric is None:
            all_keys = [str.join(".", [l, *p]) for p, l in itertools.product(paths, self.labels)]
            metric = DictMean(all_keys=all_keys).to(pl_module.device)
            setattr(self, f"{stage}_metric", metric)

        # average over diffusion steps
        timesteps = einops.reduce(timesteps, "batch diffusion -> batch", "mean")

        buckets = torch.bucketize(timesteps, self.boundaries.to(timesteps.device))

        # NOTE boundaries[idx-1] < timesteps[bucket[i]] <= boundaries[idx]
        labels = [self.labels[idx - 1] for idx in buckets]

        # labels comes last in product which makes it the fast index
        # this matches with `torch.cat` for the values
        keys = [str.join(".", [l, *p]) for p in paths for l in labels]
        values = torch.cat(leaves, dim=0)

        metric.update(keys, values)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._on_batch_end(trainer, pl_module, outputs, batch, batch_idx, stage="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._on_batch_end(trainer, pl_module, outputs, batch, batch_idx, stage="val")

    def on_train_epoch_end(self, trainer, pl_module):
        data = self.train_metric.compute()
        pl_module.log_dict({f"train_loss.{k}": v for k, v in data.items()})
        self.train_metric.reset()

    def on_validation_epoch_end(self, trainer, pl_module):
        data = self.val_metric.compute()
        pl_module.log_dict({f"val_loss.{k}": v for k, v in data.items()})
        self.val_metric.reset()
