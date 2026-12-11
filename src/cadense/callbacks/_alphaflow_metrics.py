import os

import lightning
import MDAnalysis as mda
import torch

from cadense import MPAnnT, ProteinBBT, Rigid


class EvaluateAlphaFlowMetrics(lightning.Callback):
    def __init__(self, MD_TRAJ_DIR: str):
        self.rows = []
        self.MD_TRAJ_DIR = MD_TRAJ_DIR

    def _extract_coords_universe(self, u, selection):
        num_frames = len(u.trajectory)
        coords = torch.zeros((num_frames, len(u.select_atoms(selection).positions), 3))
        for i, ts in enumerate(u.trajectory):
            coords[i] = torch.from_numpy(u.select_atoms(selection).positions)
        return coords

    def load_md_traj(self, structure_path_stem, MD_TRAJ_DIR):
        traj_paths = [f"{MD_TRAJ_DIR}/{structure_path_stem}_snapshot{i + 1}.pdb.gz" for i in range(1000)]
        traj_paths = [traj_path for traj_path in traj_paths if os.path.exists(traj_path)]
        u_md = mda.Universe(traj_paths[0], traj_paths, format="pdb", topology_format="pdb")

        return u_md

    def _compute_rmsd_from_coords(self, structure_path_stem, MD_TRAJ_DIR, coords_diff):
        """Calculate RMSD between MD and diffusion coordinates in a vectorized way.

        Args:
            coords_diff: Shape [n_atoms, 3] - single structure from diffusion model

        Returns
        -------
            Tensor of RMSD values across frames
        """
        u_md = self.load_md_traj(structure_path_stem, MD_TRAJ_DIR)
        coords_md = self._extract_coords_universe(u_md, "protein and name CA")  # shape [n_frames, n_atoms, 3]

        rmsds_per_frame = torch.zeros(coords_md.shape[0])
        # compute RMSD for each frame
        for i in range(rmsds_per_frame.shape[0]):
            coords_md_frame = coords_md[i]
            # align the coordinates
            T = Rigid.kabsch(coords_diff, coords_md_frame)
            aligned_coords_md = T.unsqueeze(-1)(coords_md_frame)
            # calculate RMSD
            squared_error = (coords_diff - aligned_coords_md).square().sum(dim=-1)
            rmsds_per_frame[i] = squared_error.mean().sqrt()  # [n_frames]
        return rmsds_per_frame

    def _compute_precision(self, structure_path_stem, MD_TRAJ_DIR, protein):
        """Calculate precision based on minimum RMSD across all frames."""
        # Extract CA coordinates from your protein model
        sample_coords, _ = protein.bbt_xyz_atom_wide
        ca_coords = sample_coords[:, 1, :]

        # Compute RMSD across all frames
        rmsd_per_frame = self._compute_rmsd_from_coords(structure_path_stem, MD_TRAJ_DIR, ca_coords)

        # Precision is the minimum RMSD across all frames
        precision = rmsd_per_frame.min().item()

        return precision

    def _extract_coords_universe(self, u, selection):
        """Extract coordinates from all frames in a vectorized way."""
        atoms = u.select_atoms(selection)
        num_frames = len(u.trajectory)
        num_atoms = len(atoms)
        coords = torch.zeros((num_frames, num_atoms, 3))

        # Store all coordinates frame by frame
        for i, ts in enumerate(u.trajectory):
            u.trajectory[i]  # Update to current frame
            coords[i] = torch.from_numpy(atoms.positions)

        return coords

    def _extract_coords_universe(self, u, selection):
        """Extract coordinates from all frames in a vectorized way."""
        atoms = u.select_atoms(selection)
        num_frames = len(u.trajectory)
        num_atoms = len(atoms)
        coords = torch.zeros((num_frames, num_atoms, 3))

        # Store all coordinates frame by frame
        for i, ts in enumerate(u.trajectory):
            u.trajectory[i]  # Update to current frame
            coords[i] = torch.from_numpy(atoms.positions)

        return coords

    def on_after_sample_batch(
        self,
        fabric: lightning.Fabric | lightning.Trainer,
        sampler,
        sample: ProteinBBTLogit,
        sample_meta: dict,
        batch: MPAnnT,
        batch_idx: int,
    ):
        sample_bbt = sample.to_bbt().cpu()

        for protein, gt_protein, annotation in zip(sample_bbt, batch.mp.p, batch.annotations):
            structure_path_stem = annotation.get(protein, "structure_path_stem")
            precision = self._compute_precision(structure_path_stem, self.MD_TRAJ_DIR, protein)
            precision_dict = {"id": annotation.get(protein, "id"), "precision": precision}
            self.rows.append(precision_dict)

    def on_validation_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        # Log mean values
        if self.rows:
            trainer.logger.log_metrics(
                {
                    key: torch.tensor([precision_dict[key] for precision_dict in self.rows]).nanmean().item()
                    for key in ["precision"]
                }
            )
