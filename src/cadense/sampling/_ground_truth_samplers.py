from typing import Callable

from torch import Tensor

from cadense import ModelingAuxData, ModelingTask, ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics
from cadense.sampling._utils import (
    GroundTruthScoreEstimator,
    NoisyGroundTruthScoreEstimator,
)

from ._predictor_corrector import PredictorCorrectorSampler


class ProteinBBTGroundTruthSampler(PredictorCorrectorSampler):
    def __init__(
        self,
        dynamics: ProteinBBTDynamics,
        ground_truth: ProteinBBT,
        aux: ModelingAuxData,
        task: ModelingTask,
        num_predictor_steps: int = 100,
        zero_com_projection_frequency: int = 10,
        alpha_t: float = 1.0,
        guidance_modules: list[Callable[[ProteinBBT, Tensor], ProteinBBTTangent]] = None,
        time_warp_exponent: int = 1,
    ):
        """Sampler for protein dynamics using ground truth score.

        We sample from the conditional SDE conditioned on `x_0 == ground_truth`, running from
        time `1` to time `0`.
        """
        super().__init__(
            dynamics=dynamics,
            score_estimator=GroundTruthScoreEstimator(ground_truth, dynamics),
            num_predictor_steps=num_predictor_steps,
            zero_com_projection_frequency=zero_com_projection_frequency,
            alpha_t=alpha_t,
            guidance_modules=guidance_modules,
            time_warp_exponent=time_warp_exponent,
        )
        self._aux = aux
        self._task = task
        self._ground_truth = ground_truth  # watch out for inplace modification later

    def sample(self, return_full_trajectory=False, zero_out_input_batch=True) -> ProteinBBT:
        """Sample a protein from the ground truth dynamics."""
        return super().sample(
            self._ground_truth,
            self._aux,
            self._task,
            return_full_trajectory=return_full_trajectory,
            zero_out_input_batch=zero_out_input_batch,
        )


class NoisyProteinBBTGroundTruthSampler(PredictorCorrectorSampler):
    def __init__(
        self,
        dynamics: ProteinBBTDynamics,
        ground_truth: ProteinBBT,
        aux: ModelingAuxData,
        task: ModelingTask,
        num_predictor_steps: int = 100,
        num_corrector_steps: int = 1,
        zero_com_projection_frequency: int = 10,
        guidance_modules: list[Callable[[ProteinBBT, Tensor], ProteinBBTTangent]] = None,
        psi: float = 0.0,
        lambda_0: float = 1.0,
        time_warp_exponent: int = 1,
    ):
        r"""Sampler for protein predictor-corrector dynamics using weakly noised ground truth score.

        Intended for testing purposes. We sample from the conditional SDE conditioned on `x_0 ~ p(x_{\delta t}|ground_truth)`,
        where the ground truth has been weakly perturbed by a small amount of noise according to
        the forward transition kernel. This is intended to act as a simple degradation to the score
        to mimic a less accurate model. The sampling runs from time `1` to time `0`.
        """
        # FIXME: pass all relevant arguments to the super class
        super().__init__(
            dynamics=dynamics,
            score_estimator=NoisyGroundTruthScoreEstimator(ground_truth, dynamics),
            num_predictor_steps=num_predictor_steps,
            num_corrector_steps=num_corrector_steps,
            zero_com_projection_frequency=zero_com_projection_frequency,
            time_warp_exponent=time_warp_exponent,
        )
        self._aux = aux
        self._task = task
        self._ground_truth = ground_truth  # watch out for inplace modification later

    def sample(self, zero_out_input_batch=True) -> ProteinBBT:
        """Sample a protein from the ground truth dynamics."""
        return super().sample(self._ground_truth, self._aux, self._task, zero_out_input_batch=zero_out_input_batch)
