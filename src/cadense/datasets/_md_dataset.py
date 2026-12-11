import os, glob
import json
import numpy as np
import re
from pathlib import Path
from typing import Any, Callable, Literal

import omegaconf
import torch
from pandas import DataFrame, notna
from torch.utils.data import Dataset
import itertools


from cadense import ProteinBBT


def _create_chain_id_to_group(
    binder_chains: list[str] | None,
    target_chains: list[str] | None,
    chain_selection: Literal["complex", "binder", "target"] = "complex",
    group_assignment: Literal["binder_target", "one_per_chain"] = "binder_target",
) -> dict[str, int]:
    if binder_chains is None:
        binder_chains = []

    if target_chains is None:
        target_chains = []

    if group_assignment == "binder_target":
        BINDER_GROUP = 0
        TARGET_GROUP = 1

        binder_mapping = {c: BINDER_GROUP for c in binder_chains}
        target_mapping = {c: TARGET_GROUP for c in target_chains}

        if chain_selection == "complex":
            return binder_mapping | target_mapping
        elif chain_selection == "binder":
            return binder_mapping
        elif chain_selection == "target":
            return target_mapping
        else:
            raise ValueError(f"{chain_selection=} not recognized")
    elif group_assignment == "one_per_chain":
        return {c: i for i, c in enumerate(itertools.chain(binder_chains, target_chains))}
    else:
        raise ValueError(f"{group_assignment=} not recognized")


def pdb_can_be_opened(pdb_path):
    try:
        if pdb_path.suffix == ".pdb":
            ProteinBBT.from_pdb(pdb_path)
        elif pdb_path.suffix == ".gz":
            ProteinBBT.from_pdb_gz(pdb_path)
        else:
            raise ValueError(f"Unsupported file extension: {pdb_path.suffix}")
        return True
    except Exception as e:
        print(f"Error reading {pdb_path}: {e}")
        return False


def cache_path_can_be_opened(cache_path):
    try:
        torch.load(cache_path, weights_only=False)
        return True
    except Exception as e:
        print(f"Error reading {cache_path}: {e}")
        return False


class AntibodyDataset(Dataset):
    def __init__(
        self,
        root: str | os.PathLike,
        cache_dir: str | os.PathLike,
        index_dataframe: DataFrame,
        structure_dir: str | os.PathLike,
        transform: Callable[[ProteinBBT, dict], Any] | None = None,
        one_group_per_chain: bool = False,
        overwrite: bool = False,
    ):
        """Dataset class for Antibody MD structure data.

        Structures from the 'structure_file_path` column of the `index_dataframe`
        are loaded as ProteinBBT objects and cached to disk.
        Returns tuple of ProteinBBT object and annotation dictionary.

        Parameters
        ----------
        root: str | os.PathLike
            The root directory of the dataset.
            This contains a cache of loaded ProteinBBT objects.

        index_dataframe: pandas.DataFrame
            Index for the dataset. Each row corresponds to one structure.
            Required columns: id, target_chains, binder_chains, structure_file_path (or structure_path_stem), release_date, pdb_code, split
            id column must label a unique structure, and must start with "md_" to make use of the generalized modeling problem machinery.
            All columns are returned in the annotations dictionary.

            Example with no additional annotations:

            index_data = [
                {
                    "id": "md_sabdab_6pzw",
                    "target_chains": None,
                    "binder_chains": [A, B],
                    "structure_file_path": 6pzw_esmfold_min.pdb_fv.pdb,
                    "release_date": None,
                    "pdb_code": "6pzw",
                    "split": "Train"
                }
            ]

        structure_dir: str | os.PathLike
            Directory which structure_file_path column in index dataframe is interpreted relative to

        transform: Callable[[ProteinBBT, dict], Any]  | None = None,
            Transform to apply to the data.
            Recieves tuple containing a ProteinBBT object and dictionary of annotations.

        one_group_per_chain: bool = False
            Whether to assign one group per chain or one group for the whole Ab.

        overwrite: bool = False
            Overwrite cached bbt objects.
        """
        self.root = Path(root).resolve()
        self.index_dataframe = index_dataframe
        self.structure_dir = Path(structure_dir).resolve()
        self.overwrite = overwrite

        # fixed options for compatibility
        self.chain_selection = "binder"
        self.subset_selection = "all"
        self.group_assignment = "one_per_chain" if one_group_per_chain else "binder_target"

    
        self.transform = transform
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.index_dataframe)

    def get_structure_path(self, row: dict):
        structure_path = self.structure_dir / row["structure_file_path"]
        return structure_path

    def get(self, structure_path: str | os.PathLike = None, row: dict = None, apply_transform: bool = False):
        chain_id_to_group = _create_chain_id_to_group(
            binder_chains=row["binder_chains"],
            target_chains=None,
            chain_selection=self.chain_selection,
            group_assignment=self.group_assignment,
        )

        chain_id_to_group_cache_key = str.join("_", [f"{k}{v}" for k, v in chain_id_to_group.items()])
        # New cache layout: {CACHE_DIR}/{base_id}/{row_id_with_snap}_{groupkey}.pt
        base_id = row.get('base_id') or row.get('id')
        id_cache_dir = self.cache_dir / base_id
        cache_path = id_cache_dir / f"{row['id']}_{chain_id_to_group_cache_key}.pt"

        protein = None
        if cache_path.exists() and not self.overwrite and cache_path_can_be_opened(cache_path):
            try:
                protein = torch.load(cache_path, weights_only=False)
                device = protein.residue_type.device
                protein = protein.to(device)  # ensure we set device for whole tensorclass
            except Exception as e:
                print(f"Error loading {cache_path}: {e}")
                # Attempt to remove corrupted cache so it can be regenerated
                try:
                    cache_path.unlink()
                except Exception as rm_e:
                    print(f"Failed to remove corrupted cache {cache_path}: {rm_e}")

        if protein is None:
            assert structure_path.exists()
            if structure_path.suffix == ".pdb":
                protein = ProteinBBT.from_pdb(structure_path, chain_id_to_group=chain_id_to_group)
            elif structure_path.suffix == ".gz":
                protein = ProteinBBT.from_pdb_gz(structure_path, chain_id_to_group=chain_id_to_group)
            elif structure_path.suffix == ".cif":
                protein = ProteinBBT.from_mmcif(structure_path, chain_id_to_group=chain_id_to_group)
            else:
                raise RuntimeError(f"unable to read {structure_path}, format not recognized")

            device = protein.residue_type.device
            protein = protein.to(device)  # ensure we set device for whole tensorclass

            id_cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(protein, cache_path)

        item = (protein, row)

        if apply_transform and self.transform is not None:
            item = self.transform(item)

        return item

    def __getitem__(self, index: int):
        row_index = self.index_dataframe.iloc[index].to_dict()
        structure_path = self.get_structure_path(row=row_index)
        return self.get(structure_path=structure_path, row=row_index, apply_transform=True)

class MolecularDynamicsDataset(AntibodyDataset):
    def __init__(
        self,
        root: str | os.PathLike,
        cache_dir: str | os.PathLike,
        structure_dir: str | os.PathLike,
        index_dataframe: DataFrame,
        transform: Callable[[ProteinBBT, dict], Any] | None = None,
        one_group_per_chain: bool = False,
        overwrite: bool = False,
        seed: int | None = None,
        temperature: float = 1.0,
        cluster_root: str | os.PathLike = None,
        sampling_mode: Literal["msm", "kmeans_inv_sqrt"] = "kmeans_inv_sqrt",
        require_sequences: bool = False,
    ): 
        """
        Dataset class for molecular dynamics frame data.

        cluster_root:
            Root directory that contains per-pdb_code directories with cluster/macrostate
            subdirs 0..K-1 and a weights file.

            For 'msm' mode:
                <cluster_root>/<pdb_code>/macro_weights.npy
                where macro_weights.npy is a 1D array of macrostate probabilities
                (already normalized).

            For 'kmeans_inv_sqrt' mode:
                <cluster_root>/<pdb_code>/cluster_weights.npy
                where cluster_weights.npy is a 1D array of normalized cluster
                probabilities from the KMeans-only pipeline.

        seed:
            Optional RNG seed for reproducible sampling.

        temperature:
            Temperature for smoothing probabilities during sampling.
            - 1.0 : use original probabilities
            - >1.0: smooth toward uniform (more diversity)
            - <1.0: sharpen toward modes
            - np.inf: uniform over available states

        sampling_mode:
            "msm"             -> use macro_weights.npy as-is (old MSM/PCCA behavior).
            "kmeans_inv_sqrt" -> use cluster_weights.npy and sample with
                                 probabilities ∝ 1/sqrt(weight_i).
        """
        root = Path(root).resolve()
        cache_dir = Path(cache_dir).resolve()

        super().__init__(
            root=root,
            index_dataframe=index_dataframe,
            structure_dir=structure_dir,
            transform=transform,
            one_group_per_chain=one_group_per_chain,
            overwrite=overwrite,
            cache_dir=cache_dir,
        )

        self.cluster_root = Path(cluster_root).resolve() if cluster_root is not None else None
        self._rng = np.random.default_rng(seed)
        self.temperature = float(temperature)
        self.sampling_mode = sampling_mode
        self.require_sequences = require_sequences

        # caches: per pdb_code
        self._macro_weights_cache: dict[str, np.ndarray | None] = {}
        self._kmeans_weights_cache: dict[str, np.ndarray | None] = {}

    def _row_strategy(self, row_traj: dict) -> str:
        # prefer row-level choice then 'random'
        s = row_traj.get("sampling_strategy", None)
        if s is None:
            s_alt = row_traj.get("strategy", None)
            s = s_alt
        if s in ("random", "cluster"):
            return s
        return "random"  # default

    # -------------------------
    # random frame strategy
    # -------------------------
    def gen_random_frame(self, traj_len, subselect_traj_to_n_frames):
        traj_len = int(traj_len)
        if subselect_traj_to_n_frames == 0:
            random_frame = torch.randint(0, traj_len, (1,)).item()
        else:
            random_frame_idxs = torch.arange(
                0,
                traj_len,
                step=max(1, traj_len // subselect_traj_to_n_frames),
            )
            random_frame = random_frame_idxs[
                torch.randint(0, len(random_frame_idxs), (1,)).item()
            ].item()
        return random_frame

    def grab_random_frame(self, row_traj, max_attempts: int = 200):
        structure_stem = row_traj["structure_path_stem"]
        traj_len = row_traj["traj_len"]
        subselect_traj_to_n_frames = row_traj["subselect_traj_to_n_frames"]
        structure_path, row = None, {}
        release_date = row_traj["release_date"]
        pdb_code = row_traj["pdb_code"]

        attempts = 0
        while not structure_path:
            if attempts >= max_attempts:
                raise FileNotFoundError(
                    f"No valid structure file found after {max_attempts} attempts "
                    f"for id={row_traj.get('id')}, stem={structure_stem}, "
                    f"traj_len={traj_len} in {self.structure_dir}"
                )
            random_frame = self.gen_random_frame(traj_len, subselect_traj_to_n_frames)
            p_pdb = self.structure_dir / f"{structure_stem}_snapshot{random_frame}.pdb"
            p_gz  = self.structure_dir / f"{structure_stem}_snapshot{random_frame}.pdb.gz"
            structure_path = p_pdb if p_pdb.exists() else (p_gz if p_gz.exists() else None)
            snap = random_frame

            row = {
                "id": f"{row_traj['id']}_{snap}",
                "base_id": row_traj["id"],
                "binder_chains": row_traj["binder_chains"],
                "target_chains": row_traj["target_chains"],
                "release_date": release_date,
                "structure_path_stem": structure_stem,
                "pdb_code": pdb_code,
                "sampling_strategy": "random",
            }

            if (structure_path is None) or (os.path.getsize(structure_path) == 0) or (not pdb_can_be_opened(structure_path)):
                structure_path = None

            attempts += 1

        return row, structure_path

    # -------------------------
    # cluster strategy helpers
    # -------------------------
    def _available_macrostate_ids(self, pdb_code: str) -> list[int]:
        """Return sorted list of cluster/macrostate directory IDs that actually exist."""
        if self.cluster_root is None:
            return []
        pdir = self.cluster_root / pdb_code
        if not pdir.exists():
            return []
        ids = []
        for child in pdir.iterdir():
            if child.is_dir() and child.name.isdigit():
                ids.append(int(child.name))
        return sorted(ids)

    @staticmethod
    def _apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
        """
        Temperature-smooth a probability vector.
        - T=1: identity
        - T>1: smooths toward uniform (p_i^(1/T))
        - 0<T<1: sharpens
        - T=inf: uniform
        Returns normalized probabilities; if degenerate, falls back to uniform.
        """
        probs = np.asarray(probs, dtype=np.float64)
        if not np.all(np.isfinite(probs)) or probs.ndim != 1 or len(probs) == 0:
            raise ValueError("Invalid probability vector.")
        if np.isinf(T):
            return np.full_like(probs, 1.0 / len(probs))
        if T <= 0:
            raise ValueError("Temperature must be positive or np.inf.")
        alpha = 1.0 / T
        out = probs ** alpha
        s = out.sum()
        if s <= 0 or not np.isfinite(s):
            return np.full_like(probs, 1.0 / len(probs))
        return out / s

    # ---------- MSM mode  ----------
    def _load_msm_macro_weights(self, pdb_code: str) -> np.ndarray | None:
        """Load and normalize macrostate weights from macro_weights.npy (MSM mode)."""
        if pdb_code in self._macro_weights_cache:
            return self._macro_weights_cache[pdb_code]

        if self.cluster_root is None:
            self._macro_weights_cache[pdb_code] = None
            return None

        weights_path = self.cluster_root / pdb_code / "macro_weights.npy"
        arr: np.ndarray | None = None
        if weights_path.exists():
            try:
                w = np.load(weights_path)
                if w.ndim != 1 or len(w) == 0:
                    arr = None
                else:
                    w = np.clip(w.astype(np.float64), a_min=0.0, a_max=None)
                    s = w.sum()
                    arr = (w / s) if s > 0 else None
            except Exception as e:
                print(f"[warn] Failed to load {weights_path}: {e}")
                arr = None
        else:
            arr = None

        self._macro_weights_cache[pdb_code] = arr
        return arr

    # ---------- KMeans + 1/sqrt(weight) mode ----------
    def _load_kmeans_inv_sqrt_weights(self, pdb_code: str) -> np.ndarray | None:
        """
        Load normalized cluster weights from cluster_weights.npy and convert to
        sampling probabilities proportional to 1 / sqrt(pop_i).

        Because pop_i ∝ weight_i (weight_i = pop_i / N), we can use
        1 / sqrt(weight_i) up to a global constant, which cancels on normalization.
        """
        if pdb_code in self._kmeans_weights_cache:
            return self._kmeans_weights_cache[pdb_code]

        if self.cluster_root is None:
            self._kmeans_weights_cache[pdb_code] = None
            return None

        w_path = self.cluster_root / pdb_code / "cluster_weights.npy"
        arr: np.ndarray | None = None
        if w_path.exists():
            try:
                w = np.load(w_path)
                if w.ndim != 1 or len(w) == 0:
                    arr = None
                else:
                    w = w.astype(np.float64)
                    # guard against zeros / numerical issues
                    w = np.clip(w, a_min=1e-12, a_max=None)
                    inv_sqrt = 1.0 / np.sqrt(w)
                    s = inv_sqrt.sum()
                    arr = (inv_sqrt / s) if s > 0 else None
            except Exception as e:
                print(f"[warn] Failed to load {w_path}: {e}")
                arr = None
        else:
            arr = None

        self._kmeans_weights_cache[pdb_code] = arr
        return arr

    def _get_cluster_weights(self, pdb_code: str) -> np.ndarray | None:
        """
        Dispatch to the appropriate weighting scheme based on sampling_mode.

        Returns a vector of probabilities over cluster indices 0..K-1, or None
        to indicate "uniform over available clusters".
        """
        if self.sampling_mode == "msm":
            return self._load_msm_macro_weights(pdb_code)
        elif self.sampling_mode == "kmeans_inv_sqrt":
            return self._load_kmeans_inv_sqrt_weights(pdb_code)
        else:
            raise ValueError(f"Unknown sampling_mode: {self.sampling_mode}")

    def _sample_macrostate(self, pdb_code: str, row_temperature: float | None = None) -> int:
        """Sample a macrostate/cluster id using (optionally temperature-smoothed) weights if present;
        otherwise uniform over existing dirs.

        row_temperature overrides the dataset-level self.temperature when provided.
        """
        avail = self._available_macrostate_ids(pdb_code)
        if not avail:
            raise FileNotFoundError(
                f"No macrostate/cluster directories found for pdb_code='{pdb_code}' under {self.cluster_root}"
            )

        weights = self._get_cluster_weights(pdb_code)
        T = self.temperature if row_temperature is None else float(row_temperature)

        if weights is not None:
            # We assume state indices are 0..K-1 in order.
            K = len(weights)
            valid = [s for s in avail if s < K]
            if not valid:
                return int(self._rng.choice(avail))
            probs = np.array([weights[s] for s in valid], dtype=np.float64)
            s = probs.sum()
            if s <= 0:
                return int(self._rng.choice(valid))
            # Temperature smoothing
            probs = self._apply_temperature(probs / s, T)
            return int(self._rng.choice(valid, p=probs))
        else:
            # no weights: uniform over available clusters
            return int(self._rng.choice(avail))

    def _pick_cluster_rep(self, pdb_code: str, macrostate: int) -> tuple[Path, int]:
        """Pick a random representative PDB from {cluster_root}/{pdb_code}/{macrostate}/.
        Returns (path, rep_idx)."""
        if self.cluster_root is None:
            raise ValueError("cluster_root is None but cluster sampling was requested.")
        rep_dir = self.cluster_root / pdb_code / str(macrostate)
        if not rep_dir.exists():
            raise FileNotFoundError(f"Macrostate/cluster directory missing: {rep_dir}")

        cand = sorted(glob.glob(str(rep_dir / f"{pdb_code}_{macrostate}_*.pdb")))
        cand_gz = sorted(glob.glob(str(rep_dir / f"{pdb_code}_{macrostate}_*.pdb.gz")))
        files = cand + cand_gz
        files = [file for file in files if os.path.getsize(file) > 1024]

        if not files:
            raise FileNotFoundError(f"No representative PDBs in {rep_dir}")
        
        pick = self._rng.integers(0, len(files))
        path = Path(files[int(pick)]).resolve()

        # extract rep index (last underscore block before extension)
        m = re.search(rf"{re.escape(pdb_code)}_{macrostate}_(\d+)\.pdb(\.gz)?$", path.name)
        rep_idx = int(m.group(1)) if m else int(pick)
        return path, rep_idx

    def grab_cluster_rep(self, row_traj):
        if self.cluster_root is None:
            raise ValueError("Row requested 'cluster' but cluster_root is None.")
        pdb_code = row_traj["pdb_code"]
        release_date = row_traj["release_date"]

        # per-row override allowed via 'sampling_temperature' column if present
        row_T = row_traj.get("sampling_temperature", None)
        macro = self._sample_macrostate(pdb_code, row_temperature=row_T)
        structure_path, rep_idx = self._pick_cluster_rep(pdb_code, macro)

        row = {
            "id": f"{row_traj['id']}_cluster{macro}_rep{rep_idx}",
            "base_id": row_traj["id"],
            "binder_chains": row_traj["binder_chains"],
            "target_chains": row_traj["target_chains"],
            "release_date": release_date,
            "structure_path_stem": row_traj.get("structure_path_stem"),
            "pdb_code": pdb_code,
            "macrostate": macro,
            "macrostate_rep": rep_idx,
            "sampling_strategy": "cluster",
            "structure_file_path": str(structure_path),
        }

        if (not structure_path.exists()) or (os.path.getsize(structure_path) == 0) or (not pdb_can_be_opened(structure_path)):
            raise RuntimeError(f"Chosen representative is unreadable: {structure_path}")
            
        return row, structure_path

    # -------------------------
    # main MD access
    # -------------------------
    def _build_from_sequences(self, row_traj: dict) -> ProteinBBT:
        """Build an idealized ProteinBBT directly from a row's `chain_sequences` (no PDB)."""
        chain_sequences = row_traj["chain_sequences"]
        if isinstance(chain_sequences, str):
            chain_sequences = json.loads(chain_sequences)

        chain_id_to_group = _create_chain_id_to_group(
            binder_chains=row_traj.get("binder_chains"),
            target_chains=None,
            chain_selection=self.chain_selection,
            group_assignment=self.group_assignment,
        )
        if not chain_id_to_group or not set(chain_id_to_group) <= set(chain_sequences):
            raise ValueError("Each binder chain must have a sequence")
        chain_sequences = {c: chain_sequences[c] for c in chain_id_to_group}

        return ProteinBBT.from_chain_sequences(chain_sequences, chain_id_to_group=chain_id_to_group)

    def get_md_frame(self, idx, apply_transform=False):
        row_traj = self.index_dataframe.iloc[idx].to_dict()

        # Sequence-only path: build an idealized structure straight from chain_sequences,
        # bypassing the PDB-open site and the .pt cache entirely.
        chain_sequences = row_traj.get("chain_sequences")
        if isinstance(chain_sequences, str):
            has_sequences = bool(chain_sequences.strip())
        elif isinstance(chain_sequences, dict):
            has_sequences = len(chain_sequences) > 0
        else:
            has_sequences = False  # None / NaN / missing -> fall through to structure path
        # Existing MD/PDB indices can carry sequence annotations as well as a
        # reference. Preserve their original frame-selection behavior.
        structure_file = row_traj.get("structure_file_path")
        has_file = notna(structure_file) and bool(structure_file)
        has_trajectory = notna(row_traj.get("structure_path_stem")) or self._row_strategy(row_traj) == "cluster"
        if has_sequences and not has_file and not has_trajectory:
            row_traj["sequence_only"] = True
            protein = self._build_from_sequences(row_traj)
            item = (protein, row_traj)
            if apply_transform and self.transform is not None:
                item = self.transform(item)
            return item
        
        if self.require_sequences:
            raise ValueError(f"Expected a sequence-only row without a structure or trajectory for {row_traj['id']!r}")

        # First check if structure_file_path is already provided
        if has_file:
            structure_path = self.get_structure_path(row=row_traj)
            item = super().get(structure_path=structure_path, row=row_traj, apply_transform=apply_transform)
            return item
        
        # If not, determine the sampling strategy and generate frame accordingly
        strategy = self._row_strategy(row_traj)
        
        if strategy == "random":
            row, structure_path = self.grab_random_frame(row_traj)
            item = super().get(structure_path=structure_path, row=row, apply_transform=apply_transform)
            return item
        
        elif strategy == "cluster":
            row, structure_path = self.grab_cluster_rep(row_traj)
            item = super().get(structure_path=structure_path, row=row, apply_transform=apply_transform)
            return item
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def __getitem__(self, idx):
        # Keep transforms applied at the boundary
        result = self.get_md_frame(idx, apply_transform=True)
        return result
