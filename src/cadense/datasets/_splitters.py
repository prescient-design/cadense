import numpy as np
import pandas as pd
from loguru import logger
from pandas import DataFrame


class NaiveSplitter:
    """Splits a dataset into train, validation and test based on a column in the dataset -- e.g. if column = "split", then the dataset should have a column "split" with values "train", "val", "test".

    :param column: The column in the dataset to split on.
    :param dataset_path: The path to the dataset.
    :type column: str
    :type dataset_path: str

    :return: The train, validation, and test sets.
    :rtype: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
    """

    def __init__(self, column: str, dataset_path: str):
        self.column = column
        self.dataset_path = dataset_path

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train = df[df[self.column] == "train"]
        val = df[df[self.column] == "val"]
        test = df[df[self.column] == "test"]

        return train, val, test


class NullSplitter:
    def __init__(self):
        pass

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return df, df, df


class RandomSplitter:
    """Randomly splits a dataset into train, validation, and test sets.

    :param dataset: The dataset to split.
    :type dataset: pd.DataFrame
    :param train_frac: The fraction of the dataset to use for training.
    :type train_frac: float
    :param val_frac: The fraction of the dataset to use for validation.
    :type val_frac: float
    :param test_frac: The fraction of the dataset to use for testing.
    :type test_frac: float
    """

    def __init__(self, train_fraction: float, val_fraction: float, test_fraction: float):
        assert abs(train_fraction + val_fraction + test_fraction - 1.0) < 1e-6, "Fractions must sum to 1.0"
        self.train_frac = train_fraction
        self.val_frac = val_fraction
        self.test_frac = test_fraction

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split the dataset into train, validation, and test sets."""
        logger.info(
            f"Splitting dataset into train ({self.train_frac}) "
            f"validation ({self.val_frac}), and test ({self.test_frac}) sets..."
        )
        perm = np.random.permutation(len(df))
        n_train = np.ceil(len(df) * self.train_frac).astype(int)
        n_val = np.ceil(len(df) * self.val_frac).astype(int)
        n_test = len(df) - (self.train_frac + self.val_frac)
        assert n_train >= 1 or self.train_frac == 0
        assert n_val >= 1 or self.val_frac == 0
        assert n_test >= 1 or self.test_frac == 0

        train = df.iloc[perm[:n_train]]
        val = df.iloc[perm[n_train : n_train + n_val]]
        test = df.iloc[perm[n_train + n_val :]]

        # test = df.sample(frac=self.test_frac)
        # train_val_df = df.drop(test.index)
        # train = train_val_df.sample(frac=self.train_frac / (self.train_frac + self.val_frac))
        # val = train_val_df.drop(train.index)

        return train, val, test

    def __repr__(self):
        return f"RandomSplitter(train_frac={self.train_frac}, val_frac={self.val_frac}, test_frac={self.test_frac})"


class OverfittingSplitter:
    def __init__(
        self,
        id: str | list[str] | None = None,
        pdb_code: str | list[str] | None = None,
        structure_file_path: str | list[str] | None = None,
        inflation_factor: int = 256,
    ):
        n_provided = sum((id is not None, pdb_code is not None, structure_file_path is not None))
        if n_provided != 1:
            raise ValueError(
                f"exactly one of `id`, `pdb_code`, and `structure_file_path` must be provided {n_provided=} {id=}, {pdb_code=}, {structure_file_path=}"
            )

        # make values into lists to support multiple conditions

        if isinstance(id, str):
            id = [id]

        if isinstance(pdb_code, str):
            pdb_code = [pdb_code]

        if isinstance(structure_file_path, str):
            structure_file_path = [structure_file_path]

        self.id = id
        self.pdb_code = pdb_code
        self.structure_file_path = structure_file_path
        self.inflation_factor = inflation_factor

    def split(self, df: DataFrame) -> tuple[DataFrame, DataFrame, DataFrame]:
        if self.id is not None:
            df = df[df.id.isin(self.id)]
        elif self.pdb_code is not None:
            df = df[df.pdb_code.isin(self.pdb_code)]
        elif self.structure_file_path is not None:
            df = df[np.logical_or.reduce([df.structure_file_path.str.contains(s) for s in self.structure_file_path])]
        else:
            raise ValueError(
                f"exactly one of `id`, `pdb_code`, and `structure_file_path` must be provided {self.id=}, {self.pdb_code=}, {self.structure_file_path=}"
            )

        assert len(df) > 0, f"{len(df)=}, {self.id=}, {self.pdb_code=}, {self.structure_file_path=}"

        logger.info(df)

        df_train = pd.concat(
            [df] * self.inflation_factor
        )  # multiply to artificially increase dataset size with one sample
        return df_train, df, df
