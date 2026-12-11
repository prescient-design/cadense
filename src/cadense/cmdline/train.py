import os
import pathlib
import warnings

import dotenv
import hydra
import lightning
import torch
from lightning.pytorch.utilities import rank_zero_only
from loguru import logger as py_logger
from omegaconf import OmegaConf

import cadense
from cadense.hydra import instantiate_dict_cfg
from cadense.hydra.utils import format_resolver

from ._utils import _configure_logger

torch.multiprocessing.set_start_method("spawn", force=True)

dotenv.load_dotenv(".env")
warnings.simplefilter("ignore")

OmegaConf.register_new_resolver("format", format_resolver, replace=True)


@hydra.main(version_base=None, config_path="../hydra_config", config_name="train")
def main(cfg):  # noqa: D103
    log_cfg = OmegaConf.to_container(cfg, throw_on_missing=True, resolve=True)

    log_rank_zero_only = cfg.get("log_rank_zero_only", True)
    _configure_logger(log_rank_zero_only=log_rank_zero_only)

    if rank_zero_only.rank == 0:
        log_cfg_yaml = OmegaConf.to_yaml(log_cfg)
        py_logger.info(f"{log_cfg_yaml}")

        log_cfg_path = (pathlib.Path.cwd() / "cfg.yaml").resolve()
        py_logger.info(f"saving config to {log_cfg_path}")
        with open(log_cfg_path, "w") as f:
            f.write(log_cfg_yaml)

    py_logger.info(f"{os.getcwd()=}")
    py_logger.info(f"{torch.__config__.parallel_info()}")
    py_logger.info(f"{os.sched_getaffinity(0)=}")
    py_logger.info(f"{os.getpid()=}")

    estimator = hydra.utils.instantiate(cfg.estimator)

    datamodule = hydra.utils.instantiate(cfg.datamodule)

    if matmul_prec := cfg.get("float32_matmul_precision"):
        py_logger.info(f"setting float_32_matmul_precision to {matmul_prec}")
        torch.set_float32_matmul_precision(matmul_prec)

    loggers = instantiate_dict_cfg(cfg.get("logger"), verbose=(rank_zero_only.rank == 0))
    wandb_logger = None
    for logger in loggers:
        if isinstance(logger, lightning.pytorch.loggers.WandbLogger):
            wandb_logger = logger

    if wandb_logger:
        py_logger.info(f"{wandb_logger.experiment.name=}")

    callbacks = instantiate_dict_cfg(cfg.get("callbacks"), verbose=(rank_zero_only.rank == 0))

    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=loggers)  # noqa: F841

    if rank_zero_only.rank == 0 and wandb_logger:
        wandb_logger.experiment.config.update({"cfg": log_cfg, "version": cadense.__version__, "cwd": os.getcwd()})

    if ckpt_path := cfg.get("ckpt_path"):
        py_logger.info(f"resuming from {ckpt_path=}")

    if cfg.get("finetune"):
        py_logger.info("finetuning from checkpoint")
        # Load only model weights, not optimizer state (fresh optimizer for finetuning)
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        estimator.load_state_dict(checkpoint["state_dict"], strict=False)
        trainer.fit(estimator, datamodule=datamodule)
    else:
        trainer.fit(estimator, datamodule=datamodule, ckpt_path=ckpt_path)

    if wandb_logger and isinstance(trainer.profiler, lightning.pytorch.profilers.PyTorchProfiler):
        import wandb

        profile_art = wandb.Artifact("trace", type="profile")
        for trace in pathlib.Path(trainer.profiler.dirpath).glob("*.pt.trace.json"):
            profile_art.add_file(trace)
        profile_art.save()

    if rank_zero_only.rank == 0:
        py_logger.info(f"{torch.cuda.max_memory_allocated()=:0.2e}")

    if wandb_logger:
        import wandb

        wandb.finish()
