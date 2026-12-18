"""
Utils for checking dependencies.

Curated from Graphein: https://github.com/a-r-j/graphein
"""

import shutil
from typing import Optional


class MissingExecutableError(Exception):
    """Raised when a required dependency is missing."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


def is_tool(name: str, error: bool = False, message: Optional[str] = None) -> bool:
    """Check whether ``name`` is on ``PATH`` and is marked as an executable.

    Source:
    https://stackoverflow.com/questions/11210104/check-if-a-program-exists-from-a-python-script

    :param name: Name of program to check for execution ability.
    :type name: str
    :param error: Whether to raise an error.
    :type error: bool. Defaults to ``False``.
    :param message: The message to display if an error is raised.
    :type message: Optional[str]. Defaults to ``None``.
    :return: Whether ``name`` is on PATH and is marked as an executable.
    :rtype: bool
    :raises MissingExecutableError: If ``error`` is ``True`` and ``name`` is
        not on ``PATH`` or is not marked as an executable.
    """
    found = shutil.which(name) is not None
    if not found and error:
        raise MissingExecutableError(f"{name}: {message}")
    return found
