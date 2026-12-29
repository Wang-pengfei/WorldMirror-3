"""Verify installed native modules. GPU execution requires an explicit device."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-gpu", action="store_true")
    args = parser.parse_args()
    if args.check_gpu:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not devices or "," in devices:
            parser.error("--check-gpu requires one explicit CUDA_VISIBLE_DEVICES entry.")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    import torchvision
    import triton
    from flash_attn_interface import flash_attn_func as fa3
    from magi_attention.api import flex_flash_attn_func

    print("torch", torch.__version__, "torchvision", torchvision.__version__, "triton", triton.__version__)
    print("FA3", fa3.__module__, "MagiAttention", flex_flash_attn_func.__module__)
    kernels = {"FA3": fa3}
    if not args.check_gpu:
        print("Imports passed. GPU execution was skipped.")
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("Select a Hopper SM90 GPU with CUDA_VISIBLE_DEVICES.")
    print("GPU", torch.cuda.get_device_name(), flush=True)

    from delta3r.models.layers.dinov3.attention_magi import magi_chunkwise_causal_attention

    def magi(q, k, v):
        return magi_chunkwise_causal_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            chunk_seq_length=16, window_size=2, sink_first_n_chunks=1,
        ).transpose(1, 2)

    kernels["MagiAttention"] = magi
    generator = torch.Generator(device="cuda").manual_seed(17)
    q, k, v, grad = [
        torch.randn((1, 64, 2, 64), generator=generator, device="cuda", dtype=torch.bfloat16)
        for _ in range(4)
    ]
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    for name, kernel in kernels.items():
        out = kernel(*inputs)
        if isinstance(out, tuple):
            out = out[0]
        grads = torch.autograd.grad(out, inputs, grad)
        if not all(torch.isfinite(x).all() for x in (out, *grads)):
            raise RuntimeError(f"{name} returned nonfinite outputs or gradients")
        print(name, "BF16 forward/backward passed", flush=True)


if __name__ == "__main__":
    main()
