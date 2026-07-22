# PARSeq-tiny-NDL MLX Conversion Notes

## Model Spec (from ONNX inspection)

- **Input**: (1, 3, 32, 384) — single text line image, RGB
- **Output**: (1, 101, 7142) — 100 decode steps + 1, over 7141 chars + EOS
- **Total params**: 9,764,390 (~10M)
- **Precision**: float32

## Architecture

```
dim = 192
num_heads = 3 (qkv_dim=576 → 576/192=3)
ffn_dim = 768 (4x expansion)
encoder_layers = 12
decoder_layers = 1
max_label_length = 100
num_classes = 7142 (7141 chars + EOS)
vocab_size = 7144 (embedding includes BOS + PAD?)
patch_size = (4, 8) → from 32x384 image → 8x48 = 384 patches
```

### Encoder (ViT-tiny-384patch)
- `patch_embed.proj`: Conv2d(3→192, k=4x8, s=4x8)
- `pos_embed`: (1, 384, 192) learnable
- `blocks[0..11]`: 12x TransformerEncoderBlock
  - LayerNorm → MultiHeadAttn(fused qkv) → residual
  - LayerNorm → MLP(192→768→192) → residual
- `norm`: final LayerNorm

### Decoder (1-layer)
- `layers[0].self_attn`: MultiHeadAttn (192→192, out_proj)
- `layers[0].cross_attn`: MultiHeadAttn (192→192, out_proj)  
- `layers[0].linear1/2`: FFN (192→768→192)
- `layers[0].norm1/2/3`: 3x LayerNorm
- `norm`: final LayerNorm

### Head
- `text_embed.embedding`: (7144, 192) — token embeddings
- `head`: Linear(192, 7142) — output classification (weight in onnx::MatMul_40783)
- `head.bias`: (7142,)

### Positional queries (decoder)
- 100 learnable position queries: onnx::Add_40812..onnx::Add_51900
  shapes (1, 1, 192), (1, 2, 192), ... (1, 100, 192)
- Plus initial query: onnx::Add_40700 = (1, 0, 192) ← empty/BOS?

## Weight Mapping (ONNX → MLX)

### Named weights (direct mapping):
- `model.encoder.*` → direct
- `model.decoder.*` → direct  
- `model.text_embed.embedding.weight` → direct
- `model.head.bias` → direct

### Anonymous MatMul weights (need position-based mapping):
- Encoder blocks: 12 blocks × 4 matmuls each = 48
  - qkv: (192, 576)
  - attn_proj: (192, 192)
  - mlp.fc1: (192, 768)
  - mlp.fc2: (768, 192)
- Decoder layer: cross/self attn + ffn
- Head: (192, 7142)

### Strategy:
1. Parse ONNX graph topologically
2. Match MatMul nodes to named bias tensors (same layer)
3. Build mapping table
4. Export as safetensors or npz for MLX loading

## Inference Flow (greedy decode, as used by NDL)
```python
# Encode
patches = patch_embed(image)  # (1, 384, 192)
patches += pos_embed
memory = encoder(patches)  # (1, 384, 192)

# Decode (autoregressive, 100 steps unrolled in ONNX)
# But NDL uses non-AR mode: refine_iters=10 in convert script
# The ONNX has it baked as a fixed computation graph
# → For MLX we can implement greedy AR or parallel decode
```

## Progress

### ✅ Done: Weight extraction
- Extracted 180 tensors to `parseq-mlx-weights.npz`
- All encoder blocks mapped (12 × {qkv, proj, fc1, fc2} + norms + biases)
- Decoder mapped: self_attn(q+kv), cross_attn(q+kv), FFN, norms
- Head, embeddings, positional queries all extracted
- ~950K difference = redundant positional query copies (harmless)

### Decoder architecture clarified:
```
self_attn:
  q_proj: (192, 192) + bias(192)
  kv_proj: (192, 384) + bias(384) ← fused K+V
  out_proj: (192, 192) + bias(192)
cross_attn:
  q_proj: (192, 192) + bias(192)  
  kv_proj: (192, 384) + bias(384) ← fused K+V from encoder memory
  out_proj: (192, 192) + bias(192)
FFN:
  linear1: (192, 768) + bias(768)
  linear2: (768, 192) + bias(192)
Norms: norm1, norm2, norm_q, norm_c
```

### ❌ Decoder mismatch found — root cause identified

**ONNX decoder is NOT parallel decode.** It's a 100-step unrolled autoregressive loop:
- `norm_q` appears 101 times (norm_q, norm_q_1, ..., norm_q_101)
- Each step feeds the previous output back as input
- `refine_iters=10` during export creates iterative refinement

**Architecture surprise:**
- self_attn: Q from `norm_q(query)`, KV from `norm_c(...)` — NOT standard self-attn!
- `norm_c` processes a **concatenation** of something (likely growing context)
- Transpose perm=[1,0,2] before matmul = batch squeeze (input is 2D not 3D)

**This means my parallel decode approach is wrong.** Need to:
1. Study PARSeq source (github.com/baudm/parseq) to understand exact decode flow
2. Implement iterative refinement decode matching ONNX behavior
3. OR implement greedy AR decode (simpler, also valid)

**Key open question:** What does `/Concat_1_output_0` (input to norm_c in self_attn) contain?
- Likely: accumulated past token embeddings + current query
- This is PARSeq's "permuted" attention pattern

### Status: Encoder ✅ verified, Decoder needs attention reshape fix

**Root cause identified (2026-07-18 session 2):**
- All weights confirmed correct (MLX == ONNX.T for every tensor)
- AR decode with refine=0 gives 100/101 position match (99%+ accuracy)
- But raw logit values differ by ~8 points at position 0
- ONNX uses 5D reshape + perm=[3,1,2,0,4] for head splitting in decoder
- This means the head interleaving pattern is different from standard (B,N,heads,dim)→(B,heads,N,dim)
- Need to trace the exact 5D reshape pattern and replicate in MLX
- K transpose uses perm=[1,2,0] (3D) which means K stored as (heads, head_dim, N) not (heads, N, head_dim)

**Next step:** Trace ONNX graph from MatMul_40717 through all reshapes/transposes to the attention matmul, 
and replicate the exact sequence in TwoStreamAttention.__call__()

**Practical status:**
- AR decode (refine=0): ~99% char accuracy, 39ms/img — USABLE as-is
- Non-AR single pass: weights correct but head reshape logic wrong → needs fix for 2.9ms speed
- ONNX CPU: 18.5ms/img, 54 img/s — current production choice
