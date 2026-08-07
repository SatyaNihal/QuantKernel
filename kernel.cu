#include <torch/extension.h>
#include <cuda_fp16.h>

#define BLOCK 64
#define WARPS_PER_CTA 8

__global__ void dequant_kernel(
    const uint8_t* __restrict__ qweight,
    const __half*  __restrict__ scales,
    __half*        __restrict__ out,
    int M, int K)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)M * (K / 2);
    if (idx >= total) return;

    int row = idx / (K / 2);
    int byte_in_row = idx % (K / 2);
    int k = byte_in_row * 2;
    int blk = k / BLOCK;

    uint8_t packed = qweight[idx];
    float s = __half2float(scales[(long)row * (K / BLOCK) + blk]);

    int q_lo = packed & 0x0F;
    int q_hi = packed >> 4;

    out[(long)row * K + k]     = __float2half((q_lo - 8) * s);
    out[(long)row * K + k + 1] = __float2half((q_hi - 8) * s);
}

__global__ void gemv_int4_kernel(
    const uint8_t* __restrict__ qweight,
    const __half*  __restrict__ scales,
    const __half*  __restrict__ x,
    __half*        __restrict__ y,
    int M, int K)
{
    int row  = blockIdx.x * WARPS_PER_CTA + (threadIdx.x / 32);
    int lane = threadIdx.x % 32;
    if (row >= M) return;

    const uint8_t* wrow = qweight + (long)row * (K / 2);
    const __half*  srow = scales  + (long)row * (K / BLOCK);

    float acc = 0.0f;

    for (int blk = 0; blk < K / BLOCK; ++blk) {
        float s = __half2float(srow[blk]);
        uint8_t packed = wrow[blk * 32 + lane];

        int q_lo = packed & 0x0F;
        int q_hi = packed >> 4;

        int k = blk * BLOCK + lane * 2;
        acc += (q_lo - 8) * s * __half2float(x[k]);
        acc += (q_hi - 8) * s * __half2float(x[k + 1]);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[row] = __float2half(acc);
}

static void check_inputs(const torch::Tensor& qweight,
                         const torch::Tensor& scales, int& M, int& K)
{
    TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(), "tensors must be on GPU");
    TORCH_CHECK(qweight.dtype() == torch::kUInt8, "qweight must be uint8");
    TORCH_CHECK(scales.dtype() == torch::kFloat16, "scales must be float16");
    TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(),
                "tensors must be contiguous");
    M = qweight.size(0);
    K = qweight.size(1) * 2;
    TORCH_CHECK(K % BLOCK == 0, "K must be divisible by 64");
    TORCH_CHECK(scales.size(0) == M && scales.size(1) == K / BLOCK,
                "scales shape mismatch");
}

torch::Tensor dequant(torch::Tensor qweight, torch::Tensor scales)
{
    int M, K;
    check_inputs(qweight, scales, M, K);

    auto out = torch::empty({M, K},
        torch::dtype(torch::kFloat16).device(qweight.device()));

    long total = (long)M * (K / 2);
    int threads = 256;
    long blocks = (total + threads - 1) / threads;

    dequant_kernel<<<blocks, threads>>>(
        qweight.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        M, K);
    return out;
}

torch::Tensor gemv_int4(torch::Tensor qweight, torch::Tensor scales,
                        torch::Tensor x)
{
    int M, K;
    check_inputs(qweight, scales, M, K);
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous(),
                "x must be contiguous float16 on GPU");
    TORCH_CHECK(x.numel() == K, "x length must equal K");

    auto y = torch::empty({M},
        torch::dtype(torch::kFloat16).device(qweight.device()));

    int threads = WARPS_PER_CTA * 32;
    int blocks  = (M + WARPS_PER_CTA - 1) / WARPS_PER_CTA;

    gemv_int4_kernel<<<blocks, threads>>>(
        qweight.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        M, K);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequant", &dequant, "INT4 dequantize (CUDA)");
    m.def("gemv_int4", &gemv_int4, "INT4 GEMV (CUDA)");
}
