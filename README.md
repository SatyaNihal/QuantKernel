# int4-gemv
CUDA kernel for FP16 matrix-vector products over 4-bit quantized weights — the core operation in LLM token generation.
## Key Idea
- INT4 block quantization (block 64, symmetric, zero point 8), two weights per byte
- Coalesced warp-per-row loads with in-register nibble unpacking
- Warp-shuffle reduction, FP32 accumulators
- CUDA C++ exposed as a PyTorch extension
## Results
Tesla T4, 320 GB/s peak:

| M × K | FP16 | INT4 | Speedup | % of peak |
| --- | ---: | ---: | ---: | ---: |
| 4096 × 4096 | 135.8 µs | 93.2 µs | 1.46× | 29.9% |
| 11008 × 4096 | 349.5 µs | 184.7 µs | 1.89× | 40.6% |
| 8192 × 8192 | 519.3 µs | 273.6 µs | 1.90× | 40.8% |

Dequant matches Python reference bit-exactly. Kernel math correct to 2.6e-04. Quantization cost 10.5%.
## Requirements
- NVIDIA GPU
- PyTorch with CUDA
- `pip install ninja`
## Compile and Run
```bash
python quant.py    # pack/unpack round trip
python test.py     # compiles kernel, runs 3-stage correctness ladder
python bench.py    # latency, bandwidth, speedup
```
