import io
import random
import string
from os import PathLike
from pathlib import Path

import lightning
import pandas as pd
import torch
from loguru import logger
from upath import UPath

from cadense import MPAnnT, ProteinBBT


def short_uid(n: int = 7):
    return str.join("", random.choices(string.ascii_uppercase + string.digits, k=n))


def _torch_save_bytes(o):
    with io.BytesIO() as f:
        torch.save(o, f)
        f.seek(0)
        return f.getvalue()


class SaveSamples(lightning.Callback):
    def __init__(self, root: str | PathLike | None = None, limit: int | None = 16, save_full_objects: bool = False):
        self.limit = limit
        self.ground_truth_written = {}
        self.save_full_objects = save_full_objects

        if root is None:
            root = UPath(".").resolve()

        self.root = UPath(root)

        if self.root.protocol in ("", "file"):
            self.root.mkdir(parents=True, exist_ok=True)

        logger.info(f"SaveSamples: {self.root=}")

        self.rows = []

    def on_after_sample_batch(
        self,
        fabric: lightning.Fabric | lightning.Trainer,
        sampler,
        sample: ProteinBBT,
        sample_meta: dict,
        batch: MPAnnT,
        batch_idx: int,
    ):
        if self.limit is not None and batch_idx >= self.limit:
            return

        sample_bbt = sample.cpu()
        sequences = sample_bbt.sequence_by_chain

        pdbs = sample_bbt.to_pdb_string()

        # use the same as the original, unnoised pdb
        gt_bbt = batch.mp.p.cpu()
        gt_sequences = gt_bbt.sequence_by_chain
        gt_pdbs = gt_bbt.to_pdb_string()

        for ann, chains, pdb, gt_pdb, gt_chain in zip(batch.annotations, sequences, pdbs, gt_pdbs, gt_sequences):
            id = ann.get("id")
            if not isinstance(id, str) or not id or Path(id).name != id or id in {".", ".."}:
                raise ValueError(f"Invalid structure ID {id!r}")
            sequence_only = ann.get("sequence_only") is True
            uid = short_uid()

            sample_path = self.root / f"{id}_{uid}.pdb"
            ground_truth_path = self.root / f"{id}_ground_truth.pdb"

            sample_path.write_text(pdb)

            if self.save_full_objects:
                sample_path_pt = self.root / f"{id}_{uid}.pt"
                sample_path_pt.write_bytes(
                    _torch_save_bytes(
                        {"sample": sample.to(torch.device("cpu")), "batch": batch.to(torch.device("cpu"))}
                    )
                )
            else:
                sample_path_pt = None

            if fabric.loggers and isinstance(fabric.logger, lightning.pytorch.loggers.WandbLogger):
                import wandb

                sample_artifact = wandb.Artifact(sample_path.stem, type="pdb")
                sample_artifact.add_reference(str(sample_path))
                fabric.logger.experiment.log_artifact(sample_artifact)

            if not sequence_only and not self.ground_truth_written.get(id, False):
                ground_truth_path.write_text(gt_pdb)
                self.ground_truth_written[id] = True

            self.rows.append(
                {
                    "id": id,
                    "s3_path_generated": str(sample_path),
                    "s3_path_seed": None if sequence_only else str(ground_truth_path),
                    "sample_path_pt": str(sample_path_pt) if self.save_full_objects else None,
                }
                | {f"chain_{k}_generated": v for k, v in chains.items()}
                | {f"chain_{k}_seed": v for k, v in gt_chain.items()}
                | {"annotations": ann}
            )

    @property
    def metrics(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)
