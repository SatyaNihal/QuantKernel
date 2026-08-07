# How to run — step by step

Four code files: `quant.py`, `kernel.cu`, `ops.py`, `test.py`, `bench.py`.
They must all sit in the same folder.

---

## Option A: Google Colab (easiest, free, nothing to install)

**1.** Go to colab.research.google.com → New notebook.

**2.** Runtime menu → Change runtime type → Hardware accelerator: **T4 GPU** → Save.

**3.** First cell — verify the GPU:
```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```
Run it (Shift+Enter). Must print `True Tesla T4`. If False, redo step 2.

**4.** Upload the files. Click the folder icon in the left sidebar → upload
button → select all five files (`quant.py`, `kernel.cu`, `ops.py`,
`test.py`, `bench.py`). They land in `/content/`, which is the working
directory — nothing else needed.

**5.** Run the pure-Python round trip (no CUDA yet):
```python
!python quant.py
```
Expect `PASS: round-trip OK` with mean rel error ~0.03-0.05.

**6.** Run the correctness ladder:
```python
!python test.py
```
First run compiles the kernel — takes 30-90 seconds and prints a wall of
nvcc output. That's normal. Then you should see Stage 1 PASS, Stage 2
PASS, and Stage 3's reported error (~2-4e-2).

**7.** Run the benchmark:
```python
!python bench.py
```
`PEAK_BW_GBS` is already set to 320, which is correct for Colab's T4.

Colab warning: files vanish when the runtime disconnects. Keep local
copies, or mount Drive (`from google.colab import drive; drive.mount('/content/drive')`)
and work from a Drive folder.

---

## Option B: Local NVIDIA GPU

**1.** Prerequisites:
- NVIDIA driver installed (`nvidia-smi` shows your GPU)
- CUDA toolkit installed (`nvcc --version` works)
- PyTorch with CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
  (pick the cu1xx that matches or is ≤ your toolkit version)

Verify: `python -c "import torch; print(torch.cuda.is_available())"` → True.
On Windows, you also need Visual Studio Build Tools (C++ workload) for nvcc
to find a host compiler; on Linux, `gcc` suffices.

**2.** Put the five files in a folder, `cd` into it.

**3.** Run in order:
```
python quant.py     # pure Python round trip — PASS expected
python test.py      # compiles kernel (slow first time), 3-stage ladder
python bench.py     # edit PEAK_BW_GBS first for your card
```

Look up your card's memory bandwidth (search "<your GPU> specs memory
bandwidth") and set `PEAK_BW_GBS` at the top of `bench.py` before trusting
the % column.

---

## Run order and what each step proves

| Step | Command | Proves | If it fails |
| --- | --- | --- | --- |
| 1 | `python quant.py` | Pack/unpack logic is self-consistent | Bug in quantize/dequantize math |
| 2 | `python test.py` stage 1 | CUDA unpack matches Python layout | Nibble order or byte indexing mismatch |
| 3 | stage 2 | Kernel math (indexing, accumulation, reduction) | Bug in gemv_int4_kernel — NOT precision |
| 4 | stage 3 | — (measures quantization error) | Never "fails"; it reports a number |
| 5 | `python bench.py` | Performance | Correct-but-slow = coalescing problem |

Debug in that order. If stage 2 fails, do not touch quant.py — stage 1
passing means the layout is fine and the bug is inside the GEMV kernel.

---

## Common errors and fixes

**`ninja: build stopped` / long C++ error wall on first import**
The nvcc compile failed. Scroll UP to the first actual error line.
Most common: toolkit/PyTorch CUDA version mismatch. On Colab this
essentially never happens; locally, reinstall PyTorch matching `nvcc --version`.

**`No CUDA device found`**
Colab: runtime type not set to GPU. Local: driver issue — check `nvidia-smi`.

**Recompile not picking up kernel edits**
`cpp_extension.load` caches by file hash; edits normally trigger a rebuild
automatically. If something seems stale, delete `~/.cache/torch_extensions`
and rerun.

**Stage 1 fails with plausible-looking but wrong values**
The classic nibble bug. Verify quant.py puts the EVEN-indexed weight in
the LOW nibble and kernel.cu extracts `& 0x0F` for the even index.

**Stage 2 error around 5e-3 but under 1e-2**
That's fine — fp16→fp32 conversion and summation order account for it.
The assert threshold already allows this.

**Benchmark shows <20% of peak**
The kernel is correct but reads are not coalescing. Check that lane
indexing reads `wrow[blk * 32 + lane]` — if you changed it to anything
that makes adjacent lanes read distant bytes, this is the symptom.

---

## What to do after everything passes

1. Screenshot / save the bench table — that's your headline result.
2. Sweep block size (change BLOCK in both quant.py and kernel.cu to 32 or
   128 — they must match) and record how stage-3 error moves.
3. Write the README leading with the numbers table.
4. First real optimization: change the kernel to read `uint32_t` per lane
   (8 weights) instead of one byte — expect a meaningful bandwidth jump.
