"""Suspend TorchFunction modes only around native optimizer operations."""

import contextlib


@contextlib.contextmanager
def suspend_modes():
    from torch.overrides import _get_current_function_mode_stack, _pop_mode_temporarily

    with contextlib.ExitStack() as stack:
        for _ in range(len(_get_current_function_mode_stack())):
            stack.enter_context(_pop_mode_temporarily())
        yield
