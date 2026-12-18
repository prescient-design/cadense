import itertools

import lightning.pytorch as pl
import optree
import torch

from cadense.metrics import DictMean


class PerDatasetLoss(pl.Callback):
    def __init__(self, labels: list[str]):
        self.labels = labels
        self.train_metric = None
        self.val_metric = None

    def _on_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, stage: str):
        B = batch.mp.shape[0]

        losses = outputs["losses"]
        paths, leaves, _ = optree.tree_flatten_with_path(losses)

        metric = getattr(self, f"{stage}_metric")

        if metric is None:
            all_keys = [str.join(".", [l, *p]) for p, l in itertools.product(paths, self.labels)]
            metric = DictMean(all_keys=all_keys).to(pl_module.device)
            setattr(self, f"{stage}_metric", metric)

        ids = [batch.annotations[i].get(batch.mp.p[i], "id") for i in range(B)]
        labels = [x.split("_")[0] for x in ids]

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
