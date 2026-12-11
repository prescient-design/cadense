import omegaconf


class ExperimentConfigurationError(Exception):
    """Raised when an experiment configuration is invalid."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


def validate_config(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
    """Validate config and make any necessary parameter alterations."""
    return cfg
