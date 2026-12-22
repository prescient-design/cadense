import sys

from lightning.pytorch.utilities import rank_zero_only
from loguru import logger


def _configure_logger(log_rank_zero_only: bool = True, *, level: str = "DEBUG"):
    fmt = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>rank {extra[rank]}: {message}</level>"
    config = {
        "handlers": [
            {"sink": sys.stderr, "format": fmt, "level": level},
        ],
        "extra": {"rank": rank_zero_only.rank},
    }
    logger.configure(**config)

    if log_rank_zero_only and rank_zero_only.rank > 0:
        logger.disable("cadense")
