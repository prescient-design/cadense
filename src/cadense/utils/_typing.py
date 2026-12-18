import os

from jaxtyping import jaxtyped


# see https://github.com/patrick-kidger/jaxtyping/issues/196
def jaxtyped_debug(f):
    if os.getenv("cadense_ENABLE_BEARTYPE", None) is not None:
        from beartype import beartype as typechecker

        return jaxtyped(f, typechecker=typechecker)
    else:
        return f
