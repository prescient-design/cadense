import json
import math
import os
import secrets
import time
import warnings
from contextlib import nullcontext

import dotenv
import hydra
import lightning.pytorch as pl
import pandas as pd
import torch
from lightning.pytorch.utilities import rank_zero_only
from loguru import logger as py_logger
from omegaconf import OmegaConf
from tqdm.auto import tqdm
from upath import UPath

import cadense
from cadense import ModelingProblem
from cadense.callbacks import SaveSamples
from cadense.hydra import instantiate_dict_cfg
from cadense.hydra.utils import format_resolver

from ._acceptance import Acceptance
from ._utils import _configure_logger

dotenv.load_dotenv(".env")

OmegaConf.register_new_resolver("format", format_resolver, replace=True)


@hydra.main(version_base=None, config_path="../hydra_config", config_name="generate")
def main(cfg):  # noqa: D103
    generate(cfg)


def _fixed_batches(cfg, dataloader):
    for epoch in range(cfg.num_generate_epochs):
        copies = cfg.num_samples_per_batch
        if cfg.get("num_samples") is not None:
            copies = min(copies, cfg.num_samples - epoch * cfg.num_samples_per_batch)
        for batch_idx, batch in enumerate(dataloader):
            yield batch_idx, batch, copies


def generate(cfg, *, structure_progress: tqdm | None = None, acceptance: Acceptance | None = None) -> pd.DataFrame:
    """Run one estimator and return the same sample index written to disk."""
    num_samples = cfg.get("num_samples")
    if num_samples is not None:
        if num_samples < 1 or cfg.num_samples_per_batch < 1:
            raise ValueError("Sample count and batch size must both be positive")
        cfg.num_generate_epochs = math.ceil(num_samples / cfg.num_samples_per_batch)
    log_cfg = OmegaConf.to_container(cfg, throw_on_missing=True, resolve=True)

    # Only the CSV/FASTA CLI supplies a shared progress bar. Preserve the
    # existing startup diagnostics for standalone Hydra runs.
    show_details = structure_progress is None or cfg.get("verbose", False)
    show_setup = show_details and rank_zero_only.rank == 0
    _configure_logger(
        log_rank_zero_only=cfg.get("log_rank_zero_only", True), level="DEBUG" if show_details else "WARNING"
    )

    if show_setup:
        py_logger.info(f"{OmegaConf.to_yaml(log_cfg)}")

    if show_details:
        py_logger.info(f"{os.getcwd()=}")
        py_logger.info(f"{torch.__config__.parallel_info()}")
        py_logger.info(f"{os.sched_getaffinity(0)=}")
        py_logger.info(f"{os.getpid()=}")

    if matmul_prec := cfg.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(matmul_prec)
        if rank_zero_only.rank == 0:
            py_logger.info(f"setting float_32_matmul_precision to {matmul_prec}")

    loggers = instantiate_dict_cfg(cfg.get("logger"), verbose=show_setup)
    wandb_logger = None
    for logger in loggers:
        if isinstance(logger, pl.loggers.WandbLogger):
            wandb_logger = logger

    if wandb_logger and rank_zero_only.rank == 0:
        py_logger.info(f"{wandb_logger.experiment.name=}")

    seed = cfg.get("seed", None)
    if seed is None:
        seed = secrets.randbits(32)
    py_logger.info(f"{seed=}")

    if rank_zero_only.rank == 0 and wandb_logger:
        wandb_logger.experiment.config.update(
            {"cfg": log_cfg, "version": cadense.__version__, "cwd": os.getcwd(), "seed": seed}
        )

    callbacks = instantiate_dict_cfg(cfg.get("callbacks"), verbose=show_setup)

    with warnings.catch_warnings():
        # Lightning's launch hint applies to distributed jobs. It otherwise
        # interrupts the shared progress bar once per model on Slurm hosts.
        if not show_details and cfg.fabric.devices == 1 and cfg.fabric.num_nodes == 1:
            warnings.filterwarnings(
                "ignore",
                message=r"The `srun` command is available on your system but is not used\.",
                module=r"lightning\.fabric\.plugins\.environments\.slurm",
            )
        fabric = hydra.utils.instantiate(cfg.fabric, callbacks=callbacks, loggers=loggers)
        fabric.launch()

    # during sampling we want ranks to generate different chains
    pl.seed_everything(seed + fabric.global_rank, verbose=show_details)

    if cfg.load_from_weights:
        if cfg.estimator.get("model") is not None:
            raise ValueError("Release models use their packaged architecture and verified safetensors")
        hparams = OmegaConf.load(cfg.estimator_cfg_path)
        estimator = hydra.utils.instantiate(hparams.estimator)
        state_dict = torch.load(
            cfg.estimator.checkpoint_path,
            weights_only=True,
            map_location=cfg.estimator.map_location,
        )
        keys = list(state_dict.keys())
        # NOTE torch.compile prepends "_orig_mod." to state_dict keys when saving
        for key in keys:
            if "_orig_mod." in key:
                new_key = key.replace("_orig_mod.", "")
                state_dict[new_key] = state_dict.pop(key)
        estimator.load_state_dict(state_dict)
    else:
        estimator = hydra.utils.instantiate(cfg.estimator)
    release_weights = getattr(estimator, "release_weights", None)
    fabric.setup(estimator)
    estimator.eval()

    # NOTE for now we sample with the same dynamics that estimator was trained with
    sampler = hydra.utils.instantiate(cfg.sampler, dynamics=estimator.dynamics, score_estimator=estimator)

    datamodule = hydra.utils.instantiate(cfg.datamodule)
    datamodule.setup("test")

    dataloader = datamodule.test_dataloader()
    if acceptance is None:
        batches = _fixed_batches(cfg, dataloader)
    else:
        if fabric.world_size != 1 or structure_progress is None:
            raise ValueError("Accepted sampling requires single-device file inference")
        (writer,) = (callback for callback in callbacks if isinstance(callback, SaveSamples))
        batches = acceptance.batches(dataloader, cfg.estimator.model, cfg.num_samples_per_batch)

    # sampling options
    return_full_trajectory = cfg.get("return_full_trajectory", False)
    trajectory_type = cfg.get("trajectory_type", None)
    verbose = cfg.get("verbose", False) and rank_zero_only.rank == 0

    if release_weights:
        if not len(dataloader):
            raise ValueError("The inference index contains no test inputs")
        if cfg.num_generate_epochs < 1 or cfg.num_samples_per_batch < 1 or sampler.num_predictor_steps < 1:
            raise ValueError("Request at least one sample and one predictor step")
        run_root = UPath(cfg.output_path)
        run_root.mkdir(parents=True, exist_ok=True)
        # Exclusive creation keeps a second invocation from overwriting the provenance
        # and fixed-seed structures of an earlier run in this directory.
        manifest = "run.json" if fabric.world_size == 1 else f"run_rank{fabric.global_rank}.json"
        metadata = {
            "seed": seed,
            "rank_seed": seed + fabric.global_rank,
            "world_size": fabric.world_size,
            "cadense_version": cadense.__version__,
            "torch_version": torch.__version__,
            "device": str(fabric.device),
            "weights": release_weights,
            "config": log_cfg,
        }
        if acceptance is not None:
            metadata["acceptance"] = acceptance.settings(cfg.estimator.model)
        with (run_root / manifest).open("x") as handle:
            json.dump(metadata, handle, indent=2)

    # The file CLI owns one structure counter across models. Standalone Hydra
    # runs can have variable batch sizes, so count all sampling batches there.
    if structure_progress is not None:
        label = "Accepted" if acceptance is not None else "Generating"
        structure_progress.set_description(f"{label} ({cfg.estimator.model})")
        progress_context = nullcontext(structure_progress)
    else:
        progress_context = tqdm(
            total=len(dataloader) * cfg.num_generate_epochs,
            desc="Generating",
            unit="batch",
            disable=not fabric.is_global_zero,
        )

    with progress_context as progress:
        step = 0
        for batch_idx, batch, copies in batches:
            sample_batch_start_time = time.perf_counter()
            if not cfg.get("zero_out_input_batch", False) and any(
                a.get("sequence_only") is True for a in batch.annotations
            ):
                raise ValueError("Sequence-only input requires zero_out_input_batch=true")
            batch = fabric.to_device(batch)

            batch.mp = ModelingProblem.padded_concatenation(
                [batch.mp] * copies,
                batch.mp.L,
            )
            batch.annotations = batch.annotations * copies

            sampler.dynamics.set_modeling_task(batch.mp.task, batch.mp.p, batch.mp.aux)
            sample, sample_meta = sampler.sample(
                batch.mp.p,
                batch.mp.aux,
                batch.mp.task,
                batch.mp.full_sequences_as_strings(),
                zero_out_input_batch=cfg.get("zero_out_input_batch", False),
                verbose=verbose,
                return_full_trajectory=return_full_trajectory,
                trajectory_type=trajectory_type,
            )

            repeat = sample.shape[0] // batch.mp.shape[0]
            batch.mp = torch.cat([batch.mp] * repeat, dim=0)
            batch.annotations = batch.annotations * repeat

            sample_batch_elapsed_time = time.perf_counter() - sample_batch_start_time
            fabric.log("seconds_per_batch", sample_batch_elapsed_time, step=step)
            fabric.log("seconds_per_sample", sample_batch_elapsed_time / sample.shape[0], step=step)

            if acceptance is not None:
                start = len(writer.rows)
            fabric.call(
                "on_after_sample_batch",
                fabric=fabric,
                sampler=sampler,
                sample=sample,
                sample_meta=sample_meta,
                batch=batch,
                batch_idx=batch_idx,
            )
            fabric.log("sampler/global_step", step, step=step)
            step = step + 1
            if acceptance is not None:
                rows = writer.rows[start:]
                if len(rows) != copies:
                    raise RuntimeError(f"Expected {copies} saved structures, got {len(rows)}")
                passed = acceptance.record_batch(cfg.estimator.model, batch.annotations[0]["id"], rows)
                if show_details:
                    progress.set_postfix(attempted=acceptance.total, rejected=acceptance.rejected, refresh=False)
                if not passed:
                    progress.refresh()  # Update elapsed time even when the accepted count is unchanged.
                progress.update(passed)
            elif fabric.is_global_zero:
                progress.update(sample.shape[0] if structure_progress is not None else 1)

    if structure_progress is not None and show_details:
        structure_progress.clear()  # Leave room for logging between models.
    fabric.call("on_sample_end", fabric=fabric, pl_module=estimator)

    # NOTE each metrics dataframe must have exactly one row per step so that they can be horizontally concatenated
    metrics = [c.metrics for c in fabric._callbacks if hasattr(c, "metrics")]
    df = pd.concat(metrics, axis=1)
    df = df.loc[:, ~df.columns.duplicated()].copy()

    sampler_settings = OmegaConf.to_container(cfg.sampler, resolve=True)
    df["sampler_settings"] = json.dumps(sampler_settings)

    output_path = UPath(cfg.output_path) / "metrics" / f"output_rank{rank_zero_only.rank}.parquet"
    if rank_zero_only.rank == 0:
        py_logger.info(f"{cfg.output_path=}")

    # Log all aggregate metrics as well
    # FIXME this should happen in on_sample_end
    for c in fabric._callbacks:
        if hasattr(c, "metrics"):
            c.on_validation_end(fabric, estimator)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path)

    if wandb_logger:
        import wandb

        # wandb.Table rejects None in string-typed columns ("None not assignable
        # to String"), which kills the whole post-generation logging step when
        # any optional metadata column (h1_seq, l1_seq, sampling_strategy, ...)
        # has a None value. We don't actually need that to be fatal — the
        # parquet metrics file is already on disk by this point — so sanitize
        # the dataframe and fall back to skipping the table on persistent error.
        df_for_wandb = df.copy()
        for col in df_for_wandb.columns:
            if df_for_wandb[col].dtype == object:
                df_for_wandb[col] = df_for_wandb[col].where(
                    df_for_wandb[col].notna(), ""
                ).astype(str)
        try:
            wandb_logger.log_table("sample_metric_table", dataframe=df_for_wandb)  # NOTE this is not aggregated across ranks
        except (TypeError, ValueError) as e:
            py_logger.warning(
                f"wandb log_table failed despite sanitization, skipping: {e}"
            )
        wandb_logger.experiment.summary["output_path"] = cfg.output_path
        wandb.finish()
    return df
