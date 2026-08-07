import torch

BLOCK = 64


def quantize(w: torch.Tensor):
    assert w.dim() == 2, "expected 2D weight matrix"
    M, K = w.shape
    assert K % BLOCK == 0, f"K={K} must be divisible by {BLOCK}"

    w = w.float()
    wb = w.reshape(M, K // BLOCK, BLOCK)

    scale = wb.abs().amax(dim=-1) / 7.0
    scale = scale.clamp(min=1e-8)

    q = torch.round(wb / scale.unsqueeze(-1)) + 8
    q = q.clamp(0, 15).to(torch.uint8)
    q = q.reshape(M, K)

    q_even = q[:, 0::2]
    q_odd = q[:, 1::2]
    qweight = (q_odd << 4) | q_even

    return qweight, scale.half()


def dequantize(qweight: torch.Tensor, scales: torch.Tensor):
    M, K_half = qweight.shape
    K = K_half * 2

    q = torch.empty(M, K, dtype=torch.int16, device=qweight.device)
    q[:, 0::2] = (qweight & 0x0F).to(torch.int16)
    q[:, 1::2] = (qweight >> 4).to(torch.int16)

    w = (q.float() - 8.0).reshape(M, K // BLOCK, BLOCK)
    w = w * scales.float().unsqueeze(-1)
    return w.reshape(M, K).half()


if __name__ == "__main__":
    torch.manual_seed(0)
    M, K = 128, 512
    w = torch.randn(M, K, dtype=torch.float16)

    qw, s = quantize(w)
    w_hat = dequantize(qw, s)

    err = (w.float() - w_hat.float()).abs()
    rel = err.mean() / w.float().abs().mean()
    print(f"packed shape: {qw.shape}, scales shape: {s.shape}")
    print(f"mean abs error:  {err.mean().item():.6f}")
    print(f"max abs error:   {err.max().item():.6f}")
    print(f"mean rel error:  {rel.item():.4f}")

    assert rel.item() < 0.20, "round-trip error too large — packing bug?"
    print("PASS: round-trip OK")