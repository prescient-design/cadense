"""Datamodule for Molecular Dynamics data and (optionally) static structures."""

import random
from typing import Any, Callable, Literal
import os

import lightning
import pandas as pd
from loguru import logger
from torch.utils.data import BatchSampler, DataLoader

from cadense import ProteinBBT
from cadense.datasets import MolecularDynamicsDataset
from cadense.transforms import StructureModelingProblemTransform

from ._collate_fn import collate_fn


class TrajectoryBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.df_indices = list(range(len(dataset.index_dataframe)))
        # Need to pass these to parent
        super().__init__(self.df_indices, batch_size, drop_last=False)

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.df_indices)

        for idx in self.df_indices:
            yield [idx] * self.batch_size  # Each idx will trigger get_md_frame

    def __len__(self):
        return len(self.dataset.index_dataframe)


class MolecularDynamicsDataModule(lightning.LightningDataModule):
    def __init__(
        self,
        root: str,
        cache: str,
        structure_dir: str,
        index_path: str,
        sampler=None,
        splitter=None,
        batch_size: int = 8,
        dataset_fraction: float = 1.0,
        num_workers: int = 8,
        one_group_per_chain: bool = False,
        pin_memory: bool = False,
        overwrite: bool = False,
        use_trajectory_sampler: bool = False,
        temperature: float = 1.0,
        cluster_root: str | os.PathLike = None,
        require_test_sequences: bool = False,
    ):
        """
        DataModule for training with MD frames (antibody-only).

        Parameters
        ----------
        root : str
            The root directory where the data is stored.
        structure_dir : str
            The path to the structure data.
        batch_size : int
            The size of the batches. This is not used if LengthBatcher is used.
        splitter : default=None
            The splitter to use for splitting the data. If None, the NaiveSplitter is used.
        one_group_per_chain : bool, default=False
            Whether to assign one group per chain or one group for the whole Ab.
        overwrite: bool = False
            Overwrite cached bbt objects
        dataset_fraction : float, default=1.0
            The fraction of the dataset to use.
        sampler : default=None
            The sampler to use. [MD: could add custom sampler -- e.g. create batches only from same trajectory]
        num_workers : int, default=8
            The number of workers to use.
        pin_memory : bool, default=True
            Whether to pin memory.
        index_path: str, default=None
            The path to index file (parquet).
        temperature: float, default=1.0
            Temperature for smoothing macrostate probabilities during sampling.
            - 1.0 : use original probabilities
            - >1.0: smooth toward uniform (more diversity)
            - <1.0: sharpen toward modes
            - np.inf: uniform over available macrostates

        cluster_root: str | os.PathLike = None,
            Root directory that contains per-pdb_code directories with macrostate
            subdirs 0..K-1 and a macro_weights.npy file.
            = structure_dir
        """
        super().__init__()

        self.root = root
        self.structure_dir = structure_dir
        self.batch_size = batch_size
        self.splitter = splitter
        self.dataset_fraction = dataset_fraction
        self.sampler = sampler
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.cache_dir = cache
        self.transform = StructureModelingProblemTransform()
        self.overwrite = overwrite
        self.use_trajectory_batching = use_trajectory_sampler
        self.temperature = temperature
        self.cluster_root = cluster_root
        self.require_test_sequences = require_test_sequences
        # load index dataframe
        assert index_path is not None, "Index path must be provided."
        self.index_dataframe = pd.read_parquet(index_path)
        logger.info(f"Index dataframe loaded with {len(self.index_dataframe)} rows")
        self.one_group_per_chain = one_group_per_chain

    def prepare_data(self):
        _ = MolecularDynamicsDataset(
            root=self.root,
            transform=self.transform,
            one_group_per_chain=self.one_group_per_chain,
            overwrite=self.overwrite,
            index_dataframe=self.index_dataframe,
            structure_dir=self.structure_dir,
            cache_dir=self.cache_dir,
            temperature=self.temperature,
            cluster_root=self.cluster_root,
        )

    def setup(self, stage: Literal["train", "val", "test"] | None = None):
        # instantiate full dataset to be split
        dset = MolecularDynamicsDataset(
            root=self.root,
            one_group_per_chain=self.one_group_per_chain,
            transform=self.transform,
            overwrite=self.overwrite,
            index_dataframe=self.index_dataframe,
            structure_dir=self.structure_dir,
            cache_dir=self.cache_dir,
            temperature=self.temperature,
            cluster_root=self.cluster_root,
        )

        df = dset.index_dataframe

        # TODO: this seems required to enforce determism during multi-gpu training
        # but it's not clear why. it is observed that re-sampling here with frac=1.0
        # somehow leads to different data lengths when creating LengthBatcher
        if self.dataset_fraction < 1.0:
            df = df.sample(frac=self.dataset_fraction)
            logger.info(f"Using a fraction of the dataset: {self.dataset_fraction} ({len(df)} examples)")

        # TODO make splitter just callable
        train_df, val_df, test_df = self.splitter.split(df)
        logger.info(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

        self.train_dataset = MolecularDynamicsDataset(
            root=self.root,
            transform=self.transform,
            one_group_per_chain=self.one_group_per_chain,
            overwrite=self.overwrite,
            index_dataframe=train_df,
            structure_dir=dset.structure_dir,
            cache_dir=self.cache_dir,
            temperature=self.temperature,
            cluster_root=self.cluster_root,
        )
        self.val_dataset = MolecularDynamicsDataset(
            root=self.root,
            transform=self.transform,
            one_group_per_chain=self.one_group_per_chain,
            overwrite=self.overwrite,
            index_dataframe=val_df,
            structure_dir=dset.structure_dir,
            cache_dir=self.cache_dir,
            temperature=self.temperature,
            cluster_root=self.cluster_root,
        )
        self.test_dataset = MolecularDynamicsDataset(
            root=self.root,
            transform=self.transform,
            one_group_per_chain=self.one_group_per_chain,
            overwrite=self.overwrite,
            index_dataframe=test_df,
            require_sequences=self.require_test_sequences,
            structure_dir=dset.structure_dir,
            cache_dir=self.cache_dir,
            temperature=self.temperature,
            cluster_root=self.cluster_root,
        )

        # no additional filtering should occur
        assert len(self.train_dataset) == len(train_df)
        assert len(self.val_dataset) == len(val_df)
        assert len(self.test_dataset) == len(test_df)

    def _get_dataloader(self, dataset, is_train=False) -> DataLoader:
        if self.sampler is not None:
            batch_sampler = self.sampler(dataset, shuffle=is_train)
        elif self.use_trajectory_batching:
            batch_sampler = TrajectoryBatchSampler(dataset, self.batch_size, shuffle=is_train)
        else:
            return DataLoader(
                dataset=dataset,
                batch_size=self.batch_size,
                shuffle=is_train,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=collate_fn,
                persistent_workers=self.num_workers > 0,
                prefetch_factor=4 if self.num_workers > 0 else None,
                drop_last=is_train,
            )

        return DataLoader(
            dataset=dataset,
            batch_sampler=batch_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_fn,
        )

    def train_dataloader(self) -> DataLoader:
        return self._get_dataloader(self.train_dataset, is_train=True)

    def val_dataloader(self) -> DataLoader:
        return self._get_dataloader(self.val_dataset, is_train=False)

    def test_dataloader(self) -> DataLoader:
        return self._get_dataloader(self.test_dataset, is_train=False)
