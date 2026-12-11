import math
from typing import Callable, Literal

import torch
from torch import Tensor

from cadense import ModelingAuxData, ModelingTask, ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics
from cadense.dynamics._dynamics import LieAlgebraElement
from cadense.guidance import TemplateResPairHarmonicPotentialGuidance
from cadense.sampling._utils import (
    edm_discretization,
    euler_step,
    zero_like_tangent,
    zero_out_groundtruth_data,
)
from cadense.utils import project_protein_bbt_to_zero_com


class PredictorCorrectorSampler:
    def __init__(
        self,
        dynamics: ProteinBBTDynamics,
        score_estimator: Callable[[ProteinBBT, ModelingAuxData, ModelingTask, Tensor], ProteinBBTTangent],
        num_predictor_steps: int = 100,
        num_corrector_steps: int = 0,
        corrector_step_size: float = 1e-2,
        zero_com_projection_frequency: int = 10,
        guidance_modules: list[Callable[[ProteinBBT, ProteinBBTDynamics, Tensor], ProteinBBTTangent]]
        | None = None,
        guidance_t_max: float = 0.5,
        alpha_t: float = 1.0,
        psi: float = 0.0,
        lambda_0: float = 1.0,
        t_max: float = 1.0,
        t_min: float = 0.0,
        time_warp_exponent: int = 1,
    ):
        """Predictor-corrector sampler for protein dynamics.

        This sampler implements predictor-corrector sampling from the reverse SDE defined by `dynamics`
        using an Euler-Maruyama predictor and overdamped Langevin dynamics corrector.
        An estimate of the score ∇log(p_t(x_t)) is provided by `score_estimator`.
        An option to perform low-temperature sampling controlled by parameters
        `psi` and `lambda_0` is also available. See Chroma SI Sec. C for details (https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06728-8/MediaObjects/41586_2023_6728_MOESM1_ESM.pdf)
        NOTE: Default parameters are set to perform Euler-Maruyama without corrector steps and without low-temperature sampling.

        Parameters
        ----------
        dynamics
            `Dynamics` defining the SDE to sample from.
        score_estimator
            A callable which returns an estimate of the score at time `t`, given `x_t` and `t`
            (where `x_t` is a `ProteinBBT`).
        num_predictor_steps
            Number of predictor steps to take between (`t_min`, `t_max`).
            If time_warp_exponent > 1, predictor time steps will be distributed non-uniformly following an EDM-like schedule (see https://arxiv.org/abs/2206.00364).
        num_corrector_steps
            Number of corrector steps to take per predictor step. Defaults to 0.
        corrector_step_size
            Step size for corrector steps. Defaults to 1e-2.
        zero_com_projection_frequency
            We project the center of mass to zero periodically. This parameter determines how many
            time steps we take between each projection.
        guidance_modules
            List of guidance modules that take a `ProteinBBT` and return a `ProteinBBTTangent`.
        guidance_t_max
            Guidance is only applied when t < guidance_t_max. At higher noise levels the
            geometric gradients are uninformative. Defaults to 0.5.
        alpha_t
            Parameterizes family of reverse SDEs. Defaults to 1.0, which is the conventional reverse SDE.
            Probability flow ODE can be obtained by setting `alpha_t = 0`.
        psi
            `Equilibration rate` parameter for low-temperature sampling. See Chroma SI Sec. C for details.
        lambda_0
            Temperature scaling parameter for low-temperature sampling. See Chroma SI Sec. C for details.
        t_max:
            Select time point in the interval (0, 1] to initialize reverse diffusion. `t_max < 1` corresponds to partial noising. Defaults to 1.0 (full noising).
        t_min
            Select time point in the interval (0, 1] to terminate reverse diffusion. Defaults to 0.0 (full denoising).
        time_warp_exponent
            Exponent controlling decay of time step size following EDM-like power law (see https://arxiv.org/abs/2206.00364). Defaults to 1 (constant step size).
        """
        self.dynamics = dynamics
        self.score_estimator = score_estimator

        self.num_predictor_steps = num_predictor_steps
        self.num_corrector_steps = num_corrector_steps
        self.corrector_step_size = corrector_step_size

        self.zero_com_projection_frequency = zero_com_projection_frequency
        self.guidance_modules = guidance_modules if guidance_modules is not None else []
        self.guidance_t_max = guidance_t_max
        self.alpha_t = alpha_t
        self.psi = psi
        self.lambda_0 = lambda_0
        assert self.psi >= 0, "psi must be non-negative."
        assert self.lambda_0 > 0, "lambda_0 must be positive."
        assert self.alpha_t >= 0, "alpha_t must be non-negative."
        self.low_temp_alpha = math.sqrt(1 + self.psi)
        self.t_max = t_max
        self.t_min = t_min
        assert self.t_max > 0 and self.t_max <= 1, "t_max must be in the interval (0, 1]."
        assert self.t_min >= 0 and self.t_min < 1, "t_min must be in the interval [0, 1)."
        assert self.t_min < self.t_max, "t_min must be less than t_max."

        self.time_warp_exponent = time_warp_exponent
        self.predictor_steps = edm_discretization(num_predictor_steps, t_min=t_min, t_max=t_max, rho=time_warp_exponent)

    def _low_temp_reverse_drift(
        self,
        time_t_features: ProteinBBT,
        time_t_score: ProteinBBTTangent,
        guidance_tangent: ProteinBBTTangent,
        t: Tensor,
        **kwargs,
    ) -> LieAlgebraElement:
        low_temp_scaling = self.dynamics.low_temp_coeffs(t, psi=self.psi, lambda_0=self.lambda_0)
        diff_coeff = self.dynamics.diffusion(t, **kwargs)
        # NOTE: guidance tangent is not weighted by low_temp_scaling
        reverse_drift = -self.dynamics.drift(time_t_features, t, **kwargs) + 0.5 * (
            1 + self.alpha_t**2
        ) * diff_coeff**2 * (low_temp_scaling * time_t_score + guidance_tangent)
        return reverse_drift

    def _check_initial_geometry(self, batch: ProteinBBT, zero_out_input_batch: bool):
        needs_reference = self.t_max < 1.0 or any(
            isinstance(g, TemplateResPairHarmonicPotentialGuidance) for g in self.guidance_modules
        )
        if needs_reference:
            message = "Partial noising and template guidance require reference coordinates"
            if zero_out_input_batch:
                raise ValueError(f"{message}. Set zero_out_input_batch=false and provide a structure.")
            # The sequence constructor places every ideal residue at a common origin.
            # Check each example, including mixed batches, before using any as a template.
            for bb, group, mask in zip(batch.bb_frames.t, batch.group_frames.t, batch.bb_mask):
                # Frame reconstruction introduces roundoff at the common origin (angstroms).
                if not mask.any() or (bb[mask].abs().max() < 1e-5 and group[mask].abs().max() < 1e-5):
                    raise ValueError(message)

    def sample(
        self,
        batch: ProteinBBT,
        aux: ModelingAuxData,
        task: ModelingTask,
        uncropped_seqs: list[list[str]] = None,
        zero_out_input_batch: bool = True,
        verbose: bool = False,
        return_full_trajectory=False,
        trajectory_type: Literal["diffuse"] | None = None,
    ) -> tuple[ProteinBBT, dict]:
        """Sample a batch from the reverse SDE.

        Parameters
        ----------
        batch
            A ProteinBBT object. The group frames, backbone frames, and torsion angles from this
            object will be replaced with noise before sampling. The batch size, the number of
            residues in each element of the batch, and the amino acid identities will all be
            identical between the returned sample and `batch`.
        aux
            Auxiliary data for score estimation.
        task
            The modeling task for score estimation.
        uncropped_seqs
            Uncropped sequences for input conditioner.
        zero_out_input_batch
            If `True`, zero out the input batch before sampling.
        verbose
            If `True`, print verbose output.
        return_full_trajectory
            If `True`, return the full trajectory of the sample.
        trajectory_type
            Type of trajectory to return. Currently only `diffuse` is supported, wherein each frame combines one predictor step and N corrector steps.

        Returns
        -------
        sample: ProteinBBT
            The final sample generated

        sample_meta: dict
            Metadata dict for sample.
            Contains `trajectory` if `return_full_trajectory` is `True`.
        """
        self._check_initial_geometry(batch, zero_out_input_batch)
        if zero_out_input_batch:
            batch = zero_out_groundtruth_data(batch)

        for guidance_module in self.guidance_modules:
            if isinstance(guidance_module, TemplateResPairHarmonicPotentialGuidance):
                guidance_module.set_template(batch)

        with torch.no_grad():
            mt, mt_base = self.score_estimator.input_conditioner(batch, aux, task, uncropped_seqs)
            mt_prev = None

        B = batch.batch_size[:1]
        t_start = torch.full(B, self.t_max, device=batch.device)
        t_end = torch.full(B, self.t_min, device=batch.device)

        assert (
            self.dynamics.topology.group_index == batch.topology.group_index
        ).all(), f"{self.dynamics.topology.group_index=}, {batch.topology.group_index=}"

        protein_t = self.dynamics.sample_conditional(batch, t_start)
        mt.p = protein_t

        assert (
            self.dynamics.topology.group_index == protein_t.topology.group_index
        ).all(), f"{self.dynamics.topology.group_index=}, {protein_t.topology.group_index=}"

        sample_meta = {}
        samples, _, _, sample_meta = self._diffuse(
            protein_t=protein_t,
            t_start=t_start,
            t_end=t_end,
            dt_corr=self.corrector_step_size,
            batch=batch,
            mt=mt,
            mt_base=mt_base,
            mt_prev=mt_prev,
            task=task,
            sample_meta=sample_meta,
            return_full_trajectory=return_full_trajectory,
        )

        return samples, sample_meta

    def _diffuse(
        self,
        *,
        protein_t,
        t_start,
        t_end,
        dt_corr,
        batch,
        mt,
        mt_base,
        mt_prev,
        task,
        sample_meta,
        return_full_trajectory=False,
    ):
        trajectory = [] if return_full_trajectory else None
        if return_full_trajectory:
            trajectory.append(protein_t)

        t = t_start
        step = 0
        while ((t - t_end) > 0).all() and step < len(self.predictor_steps) - 1:
            dt = self.predictor_steps[step] - self.predictor_steps[step + 1]
            diff_dt = torch.min(dt, t - t_end)
            protein_t, mt, mt_prev = self._diffusion_step(
                protein_t=protein_t,
                t=t,
                dt_pred=diff_dt,
                dt_corr=torch.full_like(t, dt_corr),
                batch=batch,
                mt=mt,
                mt_base=mt_base,
                mt_prev=mt_prev,
                task=task,
            )

            if return_full_trajectory:
                trajectory.append(protein_t)

            if self.zero_com_projection_frequency > 0 and (step % self.zero_com_projection_frequency == 0):
                protein_t = project_protein_bbt_to_zero_com(protein_t)
                mt.p = protein_t

            t = t - diff_dt
            step += 1

        if return_full_trajectory:
            trajectory = torch.stack(trajectory, dim=0)
            sample_meta["trajectory"] = trajectory

        return protein_t, mt, mt_prev, sample_meta

    def _diffusion_step(self, *, protein_t, t, dt_pred, dt_corr, batch, mt, mt_base, mt_prev, task):
        protein_t, mt, mt_prev = self._predictor_step(
            protein_t=protein_t, t=t, dt=dt_pred, batch=batch, mt=mt, mt_base=mt_base, mt_prev=mt_prev, task=task
        )
        for _ in range(self.num_corrector_steps):
            protein_t, mt, mt_prev, _ = self._corrector_step(
                protein_t=protein_t, t=t, dt=dt_corr, batch=batch, mt=mt, mt_base=mt_base, mt_prev=mt_prev, task=task
            )

        return protein_t, mt, mt_prev

    def _predictor_step(self, *, protein_t, t, dt, batch, mt, mt_base, mt_prev, task):
        """Euler-Maruyama predictor step."""
        neural_score, guidance_tangent, mt_prev = self._eval_score(
            protein_t=protein_t, t=t, mt=mt, mt_base=mt_base, mt_prev=mt_prev, task=task
        )

        drift = self._low_temp_reverse_drift(protein_t, neural_score, guidance_tangent, t, batch_size=batch.batch_size)

        if (t > dt).all() and self.alpha_t != 0.0:
            diffusion_coeff = self.dynamics.reverse_diffusion(self.low_temp_alpha, t, batch_size=batch.batch_size)

            noise = self.dynamics.sample_noise(
                diffusion_coeff, group_index=batch.topology.group_index, bb_mask=batch.bb_mask
            )

            tangent = drift * dt + self.alpha_t * noise * torch.sqrt(dt)
        else:
            tangent = drift * dt

        protein_t = euler_step(tangent, protein_t)
        mt.p = protein_t

        return protein_t, mt, mt_prev

    def _corrector_step(self, *, protein_t, t, dt, batch, mt, mt_base, mt_prev, task):
        """Overdamped Langevin corrector step."""
        neural_score, guidance_tangent, mt_prev = self._eval_score(
            protein_t=protein_t, t=t, mt=mt, mt_base=mt_base, mt_prev=mt_prev, task=task
        )
        score_t = neural_score + guidance_tangent

        eps = 0.5 * self.dynamics.diffusion(t, batch_size=batch.batch_size) ** 2 * dt
        noise_coefficient = math.sqrt(2) * (eps**0.5)
        noise = self.dynamics.sample_noise(
            noise_coefficient, group_index=batch.topology.group_index, bb_mask=batch.bb_mask
        )
        tangent = eps * score_t + noise

        protein_t = euler_step(tangent, protein_t)
        mt.p = protein_t

        return protein_t, mt, mt_prev, score_t
    
    def _eval_score(self, *, protein_t, t, mt, mt_base, mt_prev, task):
        with torch.no_grad():
            mt_prev, neural_score = self.score_estimator(mt, mt_base, protein_t, task, t, mt_prev)
        guidance_tangent = zero_like_tangent(neural_score)
        if (t < self.guidance_t_max).all() and self.guidance_modules:
            for guidance_module in self.guidance_modules:
                guidance_tangent = guidance_tangent + guidance_module(protein_t, self.dynamics, t)

        return neural_score, guidance_tangent, mt_prev

