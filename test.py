import torch
from quant import quantize, dequantize
import ops

torch.manual_seed(0)
DEV = "cuda"


def rel_err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs().mean() / b.abs().mean().clamp(min=1e-8)).item()


def stage1(M=256, K=1024):
    print(f"\n--- Stage 1: dequant kernel vs Python  [{M}x{K}] ---")
    w = torch.randn(M, K, dtype=torch.float16, device=DEV)
    qw, s = quantize(w)
    qw, s = qw.contiguous(), s.contiguous()

    ref = dequantize(qw, s)
    got = ops.dequant(qw, s)

    max_abs = (ref.float() - got.float()).abs().max().item()
    print(f"max abs diff: {max_abs:.2e}")
    assert max_abs < 1e-3, (
        "FAIL stage 1: packing layout mismatch between quant.py and kernel.cu.\n"
        "Check nibble order (low = even index) and byte indexing."
    )
    print("PASS")


def stage2(M=4096, K=4096):
    print(f"\n--- Stage 2: GEMV vs matmul on dequantized W  [{M}x{K}] ---")
    w = torch.randn(M, K, dtype=torch.float16, device=DEV)
    x = torch.randn(K, dtype=torch.float16, device=DEV)
    qw, s = quantize(w)
    qw, s = qw.contiguous(), s.contiguous()

    w_hat = dequantize(qw, s)
    ref = torch.matmul(w_hat.float(), x.float())
    got = ops.gemv_int4(qw, s, x)

    e = rel_err(got, ref)
    print(f"mean rel error: {e:.2e}")
    assert e < 1e-2, (
        "FAIL stage 2: kernel math bug (indexing, accumulation, or reduction).\n"
        "Quantization error is identical on both sides, so this is NOT precision loss."
    )
    print("PASS")


def stage3(M=4096, K=4096):
    print(f"\n--- Stage 3: GEMV vs matmul on ORIGINAL fp16 W  [{M}x{K}] ---")
    w = torch.randn(M, K, dtype=torch.float16, device=DEV)
    x = torch.randn(K, dtype=torch.float16, device=DEV)
    qw, s = quantize(w)
    qw, s = qw.contiguous(), s.contiguous()

    ref = torch.matmul(w.float(), x.float())
    got = ops.gemv_int4(qw, s, x)

    e = rel_err(got, ref)
    print(f"mean rel error vs fp16 truth: {e:.2e}")
    print("(this IS the quantization error — reported, not asserted)")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "No CUDA device found"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    stage1()
    stage2()
    stage3()
    stage1(M=100, K=256)
    stage2(M=1000, K=2048)
    print("\nAll stages complete.")
