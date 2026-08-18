# Apple Silicon Backend Benchmark — PARSeq-tiny OCR

Date: 2026-08-18  
Host: macOS 26.6.2, Apple Silicon M4 generation, 16? GB (unified memory)  
Model: `parseq-ndl-32x384-tiny-10.onnx` (NDL Koten OCR, PARSeq-tiny, 9.8M params, input 1×3×32×384)

## Environment

- `onnxruntime` 1.24.2 (providers: CPUExecutionProvider, CoreMLExecutionProvider)
- `mlx` 0.32.0 (Metal GPU available)
- `torch` 2.10.0 (MPS available)
- `onnx2torch` 1.5.15 (could not convert this model)

## Results

| Backend | Batch | ms / line | lines / sec | Notes |
|---|---:|---:|---:|---|
| **MLX non-AR decode** | 1 | 2.88 | 348 | channels-last, Metal, unified memory |
| **MLX non-AR decode** | 4 | 1.30 | 767 | |
| **MLX non-AR decode** | 8 | 1.04 | 958 | |
| **MLX non-AR decode** | 16 | **0.95** | **1,051** | |
| **MLX non-AR decode** | 20 | **0.94** | **1,059** | used in pipeline (reported ~26 ms for 20 crops) |
| MLX full AR forward | 1 | 20.5 | 49 | greedy autoregressive + 0 refine iters |
| MLX encoder only | 1 | 2.3 | 441 | just the ViT encoder |
| **ONNX CPU** | 1 | **18.5** | **54** | CPU baseline |
| **ONNX CoreML (ANE)** | 1 | **99.1** | **10.1** | slower than CPU for this graph |
| PyTorch MPS | — | — | — | `onnx2torch` failed on `Trilu` op |

## Key Takeaways

1. **MLX is the fastest option on this machine** when batching is used. With batch size 16–20 it reaches ~1 ms/line, roughly 20× faster than ONNX CPU and 100× faster than ONNX CoreML.

2. **ONNX CoreML / ANE is not always a win.** This PARSeq-tiny graph contains 7,529 nodes. CoreML supports 5,940 of them but partitions the graph into many sub-graphs, with frequent CPU↔ANE data transfers. The synchronization overhead makes it 5× slower than ONNX CPU and ~100× slower than batched MLX.

3. **PyTorch MPS is not directly usable here** because we only have the ONNX checkpoint, and `onnx2torch` does not support the `Trilu` operation. Even if converted, PyTorch MPS on Apple Silicon is generally slower than MLX for transformer/attention workloads due to less efficient Metal kernels and additional memory copies.

4. **Batch size matters for MLX.** Single-line inference is ~2.9 ms, but with batch=20 it drops to ~0.94 ms/line. The non-AR decode (parallel over all 101 output positions) is the key to reaching >1000 lines/sec.

## Recommendation

For this OCR pipeline on Apple Silicon, use **MLX with `batch_size=16~20` and non-AR decode**. Keep ONNX CPU as a fallback for debugging or machines without Metal. Only consider CoreML/ANE if the entire model is fully supported by CoreML and benchmarking shows it is actually faster than MLX.
