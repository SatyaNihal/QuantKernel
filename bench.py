import torch
from quant import quantize
import ops

PEAK_BW_GBS = 320.0

DEV = "cuda"
WARMUP, ITERS = 10, 100


def time_fn(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / ITERS * 1000.0


def bench_shape(M, K):
    w = torch.randn(M, K, dtype=torch.float16, device=DEV)
    x = torch.randn(K, dtype=torch.float16, device=DEV)
    qw, s = quantize(w)
    qw, s = qw.contiguous(), s.contiguous()

    t_torch = time_fn(lambda: torch.matmul(w, x))
    t_ours = time_fn(lambda: ops.gemv_int4(qw, s, x))

    bytes_moved = M * K / 2 + 2 * M * K / 64 + 2 * K + 2 * M
    bw = bytes_moved / (t_ours * 1e-6) / 1e9
    pct = 100.0 * bw / PEAK_BW_GBS

    print(f"{M:>6} x {K:<6} | fp16 {t_torch:8.1f} us | int4 {t_ours:8.1f} us "
          f"| speedup {t_torch / t_ours:4.2f}x | {bw:6.1f} GB/s ({pct:4.1f}% of peak)")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "No CUDA device found"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Assumed peak bandwidth: {PEAK_BW_GBS} GB/s (edit PEAK_BW_GBS if wrong)\n")

    shapes = [
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
        (4096, 11008),
        (11008, 4096),
        (8192, 8192),
    ]
    for M, K in shapes:
        bench_shape(M, K)

    print("\nInterpretation:")
    print(" - GEMV is memory-bound: %-of-peak is the real score.")
    print(" - 60-80% of peak = good first kernel. <20% = access pattern problem.")
    print(" - Theoretical speedup ceiling vs fp16 is ~3.9x (compression ratio).")
