import torch


class ScaleGradBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, sp_size):
        ctx.sp_size = sp_size
        return input

    @staticmethod
    def backward(ctx, grad_output):
        # Backward-only gradient compensation for replicated/SP paths.
        return grad_output * ctx.sp_size, None


def scale_grad_backward(x, sp_size):
    """Identity in forward; multiply a tensor's backward gradient by ``sp_size``.

    PyTorch custom autograd Functions do not traverse Python containers. Passing
    a list here silently returns the same list and leaves its tensor elements
    unwrapped, so callers must apply this helper element-wise.
    """
    if not torch.is_tensor(x):
        raise TypeError(
            "scale_grad_backward expects a Tensor, got "
            f"{type(x).__name__}. Apply it to each tensor in a list/tuple "
            "instead of wrapping the container itself."
        )
    return ScaleGradBackward.apply(x, sp_size)
