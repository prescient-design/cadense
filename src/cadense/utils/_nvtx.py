from contextlib import ExitStack, contextmanager

import torch


@contextmanager
def nvtx_range(label: str, disable: bool = False):
    with ExitStack() as stack:
        if torch.cuda.is_available() and not disable:
            stack.enter_context(torch.cuda.nvtx.range(label))
        yield
