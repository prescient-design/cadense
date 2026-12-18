from contextlib import ExitStack
from copy import deepcopy
from typing import Callable, Optional

import einops
import lightning.pytorch as pl
import optree
import torch

from cadense import ModelingTask, MPAnnT, ProteinBBT, ProteinBBTTangent
from cadense.dynamics import ProteinBBTDynamics
from cadense.model import (
    DiffusionConditioner,
    InputConditioner,
    MultiTrackBlockInput,
    MultiTrackModel,
)

from cadense.sampling._predictor_corrector import euler_step
from cadense.utils import nvtx_range

from .losses import GenerativeModelLoss
from .output_transforms import ScoreOutputTransformer


def reverse_step(
    pt: ProteinBBT,
    scores: ProteinBBTTangent,
    dynamics: ProteinBBTDynamics,
    t: torch.Tensor,
    dt: torch.Tensor,
) -> ProteinBBT:
    """One step update of protein BBT."""
    assert torch.all(t > 0), "Cannot reverse step at t=0"

    alpha = 1

    drift = dynamics.reverse_drift(pt, scores, alpha, t)
    diffusion_coeff = dynamics.reverse_diffusion(alpha, t)

    noise = dynamics.sample_noise(diffusion_coeff, bb_mask=pt.bb_mask, group_index=pt.topology.group_index)

    # TODO: special treatment (deterministic step) near t=0?
    tangent = drift * dt + noise * torch.sqrt(dt)
    pt = euler_step(tangent, pt)
    return pt


class Estimator(pl.LightningModule):
    """Neural network score estimator."""

    def __init__(
        self,
        dynamics: Callable[..., ProteinBBTDynamics],
        input_conditioner: Callable[..., InputConditioner],
        diffusion_conditioner: Callable[..., DiffusionConditioner],
        output_transformer: Callable[..., ScoreOutputTransformer],
        model: Callable[..., MultiTrackModel],
        loss: Callable[..., GenerativeModelLoss],
        optim: Callable[..., torch.optim.Optimizer],
        time_sampler: Callable[..., torch.Tensor] = None,
        lr_scheduler_config: Optional[dict] = None,
        lr_warmup_steps: int = 1000,
        dt_self_condition: float = 1.0 / 200.0,  # should this be a variable parameter?
        print_unused_parameters: bool = False,
        automatic_optimization: bool = True,  # whether to use automatic optimization
        num_diffusion_steps: int = 1,  # number of diffusion steps to apply per input conditioner evaluation during training/validation
        diffusion_upsample_factor: int = 1,  # factor by which to upsample the batch size for diffusion training
        trainer_accumulate_grad_batches: int = 1,  # number of batches to accumulate gradients over. on wandb: 1 trainer step = 1 step
        trainer_gradient_clip_val: float = 1.0,
        sync_after_backwards: bool = False,  # sync cuda stream after backwards to make profiling easier
        enable_nvtx: bool = False,  # emit nvtx ranges around key components
    ):
        super().__init__()
        # NOTE: automatic optimization can be turned off to allow for more fine-grained control
        # over the optimization process. This is necessary for the amortized diffusion
        # training scheme, which must be used in conjunction with DDPStrategy(find_unused_parameters=True).
        # for debugging purposes (e.g. determining unused parameters) and unit tests, it is useful to
        # set automatic_optimization to True.
        self.automatic_optimization = automatic_optimization
        if automatic_optimization:
            assert num_diffusion_steps == 1, "Automatic optimization is not supported for num_diffusion_steps > 1"

        self.save_hyperparameters(
            logger=False,
        )

        # NOTE we copy here because set_modeling_task is mutating and we don't want to include that state in the checkpoints
        self.dynamics = deepcopy(dynamics())
        self.input_conditioner = input_conditioner()
        self.diffusion_conditioner = diffusion_conditioner()
        self.model = model()
        self.output_transformer = output_transformer()
        self.loss = loss()
        self.time_sampler = time_sampler() if time_sampler is not None else None
        self.optim_factory = optim
        self.lr_scheduler_config = lr_scheduler_config
        self.lr_warmup_steps = lr_warmup_steps
        self.use_self_conditioning = self.diffusion_conditioner.use_self_conditioning
        self.dt_self_condition = dt_self_condition
        self.print_unused_parameters = print_unused_parameters
        self.num_diffusion_steps = num_diffusion_steps
        self.diffusion_upsample_factor = diffusion_upsample_factor
        # if automatic_optimization is True, then the following parameters are ignored
        self.trainer_accumulate_grad_batches = trainer_accumulate_grad_batches
        self.trainer_gradient_clip_val = trainer_gradient_clip_val
        self.enable_nvtx = enable_nvtx
        self.sync_after_backwards = sync_after_backwards

        assert self.model.num_mt_blocks == self.loss.num_mt_blocks

    def model_step(self, batch: MPAnnT, batch_idx: int, step_type: str):
        """Training step for Estimator.

        Parameters
        ----------
        batch: MPAnnT
        """
        manual_opt_training = step_type == "train" and not self.automatic_optimization

        with torch.no_grad():
            mp = batch.mp  # we don't use the time step from the batch
            aux = mp.aux
            task = mp.task
            p = mp.p
            # p0 = p.to_bbt_()
            uncropped_seqs = mp.full_sequences_as_strings()

        if manual_opt_training:
            is_update_step = (batch_idx + 1) % self.trainer_accumulate_grad_batches == 0
            if is_update_step:
                opt = self.optimizers()
                opt.zero_grad(set_to_none=True)

        # input conditioning
        # no time conditioning here
        # approximately corresponds to af3 algo 1 L1-4
        # mt_base holds si_input and z_ji_relative_positional_encoding (see af3 algo 2)
        with nvtx_range("Estimator.input_conditioner", disable=not self.enable_nvtx):
            mt_in, mt_base_in = self.input_conditioner(p, aux, task, uncropped_seqs)

        if self.diffusion_upsample_factor > 1:
            assert p.B == 1, "Diffusion upsampling is only supported for batch size 1"
            mt_in = torch.cat([mt_in] * self.diffusion_upsample_factor, dim=0)
            mt_base_in = torch.cat([mt_base_in] * self.diffusion_upsample_factor, dim=0)
            aux = torch.cat([aux] * self.diffusion_upsample_factor, dim=0)
            task = torch.cat([task] * self.diffusion_upsample_factor, dim=0)
            p = torch.cat([p] * self.diffusion_upsample_factor, dim=0)
            batch.timestep = torch.cat([batch.timestep] * self.diffusion_upsample_factor, dim=0)

        if manual_opt_training:
            # prepare for amortized diffusion training
            # mt0 and mt_base are used to accumulate the gradients w.r.t. the conditioner outputs
            # over multiple diffusion steps. need to detach to prevent grad calculation
            # through the input conditioner at every diffusion module backward call.
            mt0 = mt_in.detach().requires_grad_()
            mt_base = mt_base_in.detach().requires_grad_()
        else:
            mt0 = mt_in
            mt_base = mt_base_in

        losses_acc = None
        timesteps = []
        for _ in range(self.num_diffusion_steps):
            # sample t ~ U(0,1)
            if self.time_sampler is not None:
                t = self.time_sampler(batch.timestep.size(), device=batch.timestep.device)
            else:
                t = torch.rand_like(batch.timestep)
            t = t.clamp(min=1e-3)
            timesteps.append(t)

            # set modeling task on dynamics
            self.dynamics.set_modeling_task(task, p, aux)

            with nvtx_range("Estimator._self_conditioning", disable=not self.enable_nvtx):
                pt, ground_truth_scores, mt_prev = self._self_conditioning(t, mp, task, p, mt0, mt_base)

            # diffusion conditioning
            # see af3 alg 2
            mt0.p = pt  # supply noised protein to diffusion module
            mt = self.diffusion_conditioner(mt0, mt_base, t, mt_prev)

            # run model
            with nvtx_range("Estimator.model", disable=not self.enable_nvtx):
                outputs = self.model(mt, task, dynamics=self.dynamics)

            with nvtx_range("Estimator.loss", disable=not self.enable_nvtx):
                losses = self.loss(outputs, ground_truth_scores, p, mp.p.residue_type, task, self.dynamics, t)

            if manual_opt_training:
                # accumulate gradients in diffusion module over one input conditioner call
                diffusion_loss = einops.reduce(losses["total"], "b -> ", "sum")

                with ExitStack() as stack:
                    if isinstance(self.trainer.model, pl.utilities.types.DistributedDataParallel):
                        stack.enter_context(
                            self.trainer.model.no_sync()
                        )  # TODO understand this better. Documentation suggests this must wrap forwards as well to prevent sync
                    loss_normalization = self.num_diffusion_steps * self.trainer_accumulate_grad_batches

                    with nvtx_range("Estimator.manual_backward(diffusion_loss)", disable=not self.enable_nvtx):
                        self.manual_backward(diffusion_loss / loss_normalization)
                        if self.sync_after_backwards:
                            torch.cuda.synchronize()

            losses_acc = losses if losses_acc is None else optree.tree_map(lambda x, y: x + y, losses_acc, losses)

        if manual_opt_training:
            # one step of optimization for the input conditioner
            # this is equivalent to performing mt_in.z1d.backwards(mt0.z1d.grad), etc.
            # the contracted form was chosen to make it compatible with lightning manual_backward
            # API. the individual terms are summed to ensure only one graph traversal is performed.
            input_conditioner_loss = (
                (mt_in.z1d * mt0.z1d.grad).sum()
                + (mt_in.z2d * mt0.z2d.grad).sum()
                + (mt_base_in.z1d * mt_base.z1d.grad).sum()
                + (mt_base_in.z2d * mt_base.z2d.grad).sum()
            )

            with nvtx_range("Estimator.manual_backward(input_conditioner_loss)", disable=not self.enable_nvtx):
                # NOTE with ddp find_unused_parameters is necessary because of how we break the graph in manual_opt_training
                self.manual_backward(input_conditioner_loss)
                if self.sync_after_backwards:
                    torch.cuda.synchronize()

            if is_update_step:
                # update gradients in all modules
                self.clip_gradients(
                    opt,
                    gradient_clip_val=self.trainer_gradient_clip_val,
                    gradient_clip_algorithm="norm",
                )
                self._manual_lr_warmup(opt)
                opt.step()

        losses_acc = optree.tree_map(lambda x: x / self.num_diffusion_steps, losses_acc)
        aux_out = {
            "outputs": outputs,
            "gt": ground_truth_scores,
            "timesteps": torch.stack(timesteps, dim=-1),
        }  # aux data for debugging

        return losses_acc, aux_out

    def _self_conditioning(self, t, mp, task, p0, mt0, mt_base):
        with torch.no_grad():
            u = torch.rand(1)  # sample u ~ U(0,1); try not to use numpy
            if self.use_self_conditioning and u < 0.5:
                # ---- follow RFDiffusion Supp Alg 3
                # perturb system to min(t + dt, 1.0)
                t_plus_dt = torch.minimum(
                    t + self.dt_self_condition, torch.ones_like(t)
                )  # we assume t never exactly reaches 1.0
                dt = t_plus_dt - t
                pt_plus_dt = self.dynamics.sample_conditional(p0, t_plus_dt)

                # update towards pt using ground truth tangents
                scores = self.dynamics.score(p0, pt_plus_dt, t_plus_dt, mp.p.residue_type)
                pt = reverse_step(pt_plus_dt, scores, self.dynamics, t_plus_dt, dt)

                # compute GT scores
                ground_truth_scores = self.dynamics.score(p0, pt, t, mp.p.residue_type)  # ProteinBBTTangent

                # self-conditioning output
                mt_t_plus_dt = mt0.clone()
                mt_t_plus_dt.p = pt_plus_dt  # supply noised protein to diffusion module
                mt_t_plus_dt = self.diffusion_conditioner(mt_t_plus_dt, mt_base, t_plus_dt, None)
                # last block's MultiTrackBlockInput
                mt_prev = self.model(mt_t_plus_dt, task, dynamics=self.dynamics)[-1][0]
            else:
                pt = self.dynamics.sample_conditional(p0, t)
                ground_truth_scores = self.dynamics.score(p0, pt, t, mp.p.residue_type)  # ProteinBBTTangent
                mt_prev = None
        return pt, ground_truth_scores, mt_prev

    def training_step(self, batch: MPAnnT, batch_idx: int):
        """Take training step for Estimator.

        Parameters
        ----------
        batch: MPAnnT
        """
        B = batch.mp.shape[0]

        with nvtx_range("Estimator.model_step(train)"):
            losses, aux_out = self.model_step(batch, batch_idx, step_type="train")

        # mean over batch
        losses_reduced = optree.tree_map(lambda x: einops.reduce(x, "b -> ", "mean"), losses)

        # flatten keys before we log
        keys_flat, values_flat, _ = optree.tree_flatten_with_path(losses_reduced)
        keys_flat = ["train_loss.all." + str.join(".", p) for p in keys_flat]
        log_dict = dict(zip(keys_flat, values_flat))
        log_dict["train_loss"] = log_dict["train_loss.all.total"]

        self.log_dict(
            log_dict,
            batch_size=B,
            sync_dist=True,
        )

        return {"loss": losses_reduced["total"], "losses": losses, "aux_out": aux_out}

    def validation_step(self, batch: MPAnnT, batch_idx: int):
        """Take validation step for Estimator.

        Parameters
        ----------
        batch: MPAnnT
        """
        B = batch.mp.shape[0]
        losses, aux_out = self.model_step(batch, batch_idx, step_type="val")

        # mean over batch
        losses_reduced = optree.tree_map(lambda x: einops.reduce(x, "b -> ", "mean"), losses)

        # flatten keys before we log
        keys_flat, values_flat, _ = optree.tree_flatten_with_path(losses_reduced)
        keys_flat = ["val_loss.all." + str.join(".", p) for p in keys_flat]
        log_dict = dict(zip(keys_flat, values_flat))
        log_dict["val_loss"] = log_dict["val_loss.all.total"]
        self.log_dict(
            log_dict,
            batch_size=B,
            sync_dist=True,
        )

        return {"loss": losses_reduced["total"], "losses": losses, "aux_out": aux_out}

    def forward(
        self,
        mt: MultiTrackBlockInput,
        mt_base: MultiTrackBlockInput,
        pt: ProteinBBT,
        task: ModelingTask,
        t: torch.Tensor,
        mt_prev: MultiTrackBlockInput = None,
    ) -> ProteinBBTTangent:
        """Forward pass of Estimator.

        Parameters
        ----------
        mt: MultiTrackBlockInput
            MultiTrackBlockInput output from input_conditioner, which is
            reused at every diffusion step.
        mt_base: MultiTrackBlockInput
            MultiTrackBlockInput output from input_conditioner that holds base embeddings,
            which is reused at every diffusion step.
        pt: ProteinBBT
            ProteinBBT at current time step.
        task: ModelingTask
            Modeling task.
        t: torch.Tensor
            Time for dynamics.
        mt_prev: MultiTrackBlockInput
            MultiTrackBlockInput output from previous time step model block.

        Returns
        -------
        ProteinBBTTangent
            Predicted scores or VFs.
        """
        mt = self.diffusion_conditioner(mt.clone(), mt_base, t, mt_prev)
        # last block's output MultiTrackBlockInput, preds
        mt_prev, preds = self.model(mt, task, dynamics=self.dynamics)[-1]
        preds = self.output_transformer(pt, mt_prev.p, preds, self.dynamics, t)

        return mt_prev, preds

    def configure_optimizers(self):  # noqa: D102
        optimizer = self.optim_factory(params=self.parameters())

        out = {"optimizer": optimizer}

        if self.lr_scheduler_config:
            scheduler = self.lr_scheduler_config.pop("scheduler")
            out["lr_scheduler"] = {
                "scheduler": scheduler(optimizer),
                **self.lr_scheduler_config,
            }

        return out

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):  # noqa: D102
        self._manual_lr_warmup(optimizer)
        optimizer.step(closure=optimizer_closure)

    def _manual_lr_warmup(self, optimizer):  # noqa: D102
        # manually warm up lr without a scheduler
        if self.trainer.global_step < self.lr_warmup_steps:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / self.lr_warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.optim_factory.keywords["lr"]

    def on_after_backward(self):  # noqa: D102
        if self.print_unused_parameters:
            for k, v in self.named_parameters():
                if v.grad is None:
                    print(k)
