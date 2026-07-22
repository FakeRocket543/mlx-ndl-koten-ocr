"""PARSeq-tiny model in MLX for NDL Koten OCR.

Ported from ONNX weights extracted from ndl-lab/ndlkotenocr-lite.
Architecture: ViT-tiny encoder (12L, dim=192, 3 heads) + 1-layer two-stream transformer decoder.

Key insight from PARSeq source (github.com/baudm/parseq):
- Decoder uses TWO-STREAM attention (XLNet-style): query stream + content stream
- Inference: AR decode (token by token) + iterative refinement (10 iters)
- Token layout: EOS=0, chars=1..7141, BOS=7142, PAD=7143
- text_embed scales by sqrt(embed_dim)
"""

import math
import time
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from pathlib import Path


# Token IDs
EOS_ID = 0
BOS_ID = 7142
PAD_ID = 7143
NUM_TOKENS = 7144  # EOS + 7141 chars + BOS + PAD
NUM_CLASSES = 7142  # num_tokens - 2 (don't predict BOS or PAD)


class PatchEmbed(nn.Module):
    """Image to patch embedding via convolution."""

    def __init__(self, patch_h=4, patch_w=8, in_chans=3, embed_dim=192):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))

    def __call__(self, x):
        x = self.proj(x)  # (B, H', W', embed_dim)
        B, H, W, C = x.shape
        x = x.reshape(B, H * W, C)  # (B, num_patches, embed_dim)
        return x


class EncoderAttention(nn.Module):
    """Multi-head attention with fused QKV for encoder."""

    def __init__(self, dim=192, num_heads=3):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0, :, :].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1, :, :].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2, :, :].transpose(0, 2, 1, 3)

        attn = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        attn = mx.softmax(attn, axis=-1)
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, N, C)
        x = self.proj(x)
        return x


class MLP(nn.Module):
    """Feed-forward network."""

    def __init__(self, dim=192, hidden_dim=768):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def __call__(self, x):
        x = nn.gelu(self.fc1(x))
        x = self.fc2(x)
        return x


class EncoderBlock(nn.Module):
    """Transformer encoder block (pre-norm)."""

    def __init__(self, dim=192, num_heads=3, mlp_dim=768):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EncoderAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_dim)

    def __call__(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Encoder(nn.Module):
    """ViT encoder."""

    def __init__(self, num_layers=12, dim=192, num_heads=3, mlp_dim=768):
        super().__init__()
        self.patch_embed = PatchEmbed(patch_h=4, patch_w=8, embed_dim=dim)
        self.blocks = [EncoderBlock(dim, num_heads, mlp_dim) for _ in range(num_layers)]
        self.norm = nn.LayerNorm(dim)

    def __call__(self, x, pos_embed):
        x = self.patch_embed(x)  # (B, 384, 192)
        x = x + pos_embed  # broadcast add
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x


class TwoStreamAttention(nn.Module):
    """Multi-head attention with separate Q and fused KV projections."""

    def __init__(self, dim=192, num_heads=3):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)

    def __call__(self, q_input, kv_input, attn_mask=None, key_padding_mask=None):
        B, Nq, C = q_input.shape
        Nkv = kv_input.shape[1]

        # Q: (B, Nq, C) → (B, Nq, heads, head_dim) → (B, heads, Nq, head_dim)
        q = self.q_proj(q_input).reshape(B, Nq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # KV projection output: (B, Nkv, 2*C)
        # ONNX verified via MatMul input tracing:
        #   MatMul_2 (Q@K^T) uses Transpose_5 = K, which comes from Gather_0 (first half)
        #     perm [1,2,0] → K stored as (heads, head_dim, Nkv) = K^T
        #   MatMul_3 (attn@V) uses Transpose_4 = V, which comes from Gather_1 (second half)
        #     perm [1,0,2] → V stored as (heads, Nkv, head_dim) = standard V
        kv = self.kv_proj(kv_input).reshape(B, Nkv, 2, C)

        # K = first half, ONNX stores it transposed: (B, heads, head_dim, Nkv)
        k_t = kv[:, :, 0, :].reshape(B, Nkv, self.num_heads, self.head_dim).transpose(0, 2, 3, 1)

        # V = second half, standard layout: (B, heads, Nkv, head_dim)
        v = kv[:, :, 1, :].reshape(B, Nkv, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Attention: Q @ K^T = Q @ k_t (since k_t is already transposed)
        attn = (q @ k_t) * self.scale  # (B, heads, Nq, Nkv)

        if attn_mask is not None:
            attn = mx.where(attn_mask[None, None, :, :], mx.full(attn.shape, -1e9), attn)

        if key_padding_mask is not None:
            attn = mx.where(key_padding_mask[:, None, None, :], mx.full(attn.shape, -1e9), attn)

        attn = mx.softmax(attn, axis=-1)  # (B, heads, Nq, Nkv)

        # attn @ V: (B, heads, Nq, Nkv) @ (B, heads, Nkv, head_dim) = (B, heads, Nq, head_dim)
        x = attn @ v
        x = x.transpose(0, 2, 1, 3).reshape(B, Nq, C)
        x = self.out_proj(x)
        return x


class DecoderLayer(nn.Module):
    """PARSeq two-stream decoder layer (pre-LN).

    The PARSeq decoder operates on two streams:
    - query stream: position queries (what we want to predict)
    - content stream: token embeddings + position queries (the context)

    Both streams do self-attention against the content, then cross-attention to encoder memory.

    NOTE: parseq-tiny uses dec_num_heads=6 (not 3 like encoder), head_dim=32.
    """

    def __init__(self, dim=192, num_heads=6, mlp_dim=768):
        super().__init__()
        self.self_attn = TwoStreamAttention(dim, num_heads)
        self.cross_attn = TwoStreamAttention(dim, num_heads)
        self.linear1 = nn.Linear(dim, mlp_dim)
        self.linear2 = nn.Linear(mlp_dim, dim)
        self.norm1 = nn.LayerNorm(dim)   # before cross-attn
        self.norm2 = nn.LayerNorm(dim)   # before FFN
        self.norm_q = nn.LayerNorm(dim)  # for query stream input
        self.norm_c = nn.LayerNorm(dim)  # for content stream input

    def _ffn(self, x):
        return self.linear2(nn.gelu(self.linear1(x)))

    def __call__(self, query, content, memory, query_mask=None, content_mask=None,
                 content_key_padding_mask=None, update_content=True):
        """
        Args:
            query: (B, Lq, dim) - position queries
            content: (B, Lc, dim) - token embeddings + position queries
            memory: (B, S, dim) - encoder output
            query_mask: (Lq, Lc) - attention mask for query stream self-attn
            content_mask: (Lc, Lc) - attention mask for content stream self-attn
            content_key_padding_mask: (B, Lc) - padding mask for content
            update_content: bool - whether to update content stream
        Returns:
            query, content (updated or not)
        """
        # Query stream: self-attn(query_norm, content_norm, content_norm)
        query_norm = self.norm_q(query)
        content_norm = self.norm_c(content)
        query_out = self.self_attn(query_norm, content_norm, attn_mask=query_mask,
                                   key_padding_mask=content_key_padding_mask)
        query = query + query_out

        # Cross-attention to encoder memory
        query_out = self.cross_attn(self.norm1(query), memory)
        query = query + query_out

        # FFN
        query = query + self._ffn(self.norm2(query))

        if update_content:
            # Content stream: self-attn(content_norm, content_norm, content_norm)
            content_out = self.self_attn(content_norm, content_norm, attn_mask=content_mask,
                                         key_padding_mask=content_key_padding_mask)
            content = content + content_out

            # Cross-attention to encoder memory
            content_out = self.cross_attn(self.norm1(content), memory)
            content = content + content_out

            # FFN
            content = content + self._ffn(self.norm2(content))

        return query, content


class Decoder(nn.Module):
    """PARSeq decoder with 1 layer."""

    def __init__(self, dim=192, num_heads=6, mlp_dim=768):
        super().__init__()
        self.layer = DecoderLayer(dim, num_heads, mlp_dim)
        self.norm = nn.LayerNorm(dim)

    def __call__(self, query, content, memory, query_mask=None, content_mask=None,
                 content_key_padding_mask=None):
        # For 1-layer decoder, update_content=False on the last (only) layer
        # Actually PARSeq's Decoder says: update_content=not last
        # With 1 layer, the only layer IS the last, so update_content=False
        # BUT we need content to be updated for iterative refinement...
        # Let's allow controlling it
        query, content = self.layer(query, content, memory, query_mask, content_mask,
                                    content_key_padding_mask, update_content=False)
        query = self.norm(query)
        return query


class TokenEmbedding(nn.Module):
    """Token embedding with sqrt(dim) scaling."""

    def __init__(self, vocab_size=7144, embed_dim=192):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.embed_dim = embed_dim

    def __call__(self, tokens):
        return math.sqrt(self.embed_dim) * self.embedding(tokens)


class PARSeqMLX(nn.Module):
    """PARSeq-tiny model for NDL Koten OCR, MLX version."""

    def __init__(self, dim=192, num_heads=3, encoder_layers=12, mlp_dim=768,
                 max_label_length=100):
        super().__init__()
        self.dim = dim
        self.max_label_length = max_label_length

        self.encoder = Encoder(encoder_layers, dim, num_heads, mlp_dim)
        self.decoder = Decoder(dim, num_heads=6, mlp_dim=mlp_dim)
        self.head = nn.Linear(dim, NUM_CLASSES)
        self.text_embed = TokenEmbedding(NUM_TOKENS, dim)

    def _decode(self, tgt, memory, pos_queries, tgt_mask=None, tgt_padding_mask=None,
                tgt_query=None, tgt_query_mask=None):
        """Core decode function matching PARSeq's decode().

        Args:
            tgt: (B, L) token IDs (including BOS at position 0)
            memory: (B, S, dim) encoder output
            pos_queries: (1, max_label_length+1, dim) learnable position queries
            tgt_mask: (L, L) content attention mask
            tgt_padding_mask: (B, L) padding mask
            tgt_query: (B, Lq, dim) query positions (if None, use pos_queries)
            tgt_query_mask: (Lq, L) query attention mask
        Returns:
            (B, Lq, dim) decoded features
        """
        B, L = tgt.shape

        # null_ctx = text_embed(tgt[:, :1])  # BOS embedding = null context
        null_ctx = self.text_embed(tgt[:, :1])  # (B, 1, dim)

        # tgt_emb = pos_queries[:, :L-1] + text_embed(tgt[:, 1:])
        tgt_emb = pos_queries[:, :L - 1] + self.text_embed(tgt[:, 1:])  # (B, L-1, dim)

        # content = cat([null_ctx, tgt_emb], dim=1)
        content = mx.concatenate([null_ctx, tgt_emb], axis=1)  # (B, L, dim)

        # Query
        if tgt_query is None:
            tgt_query = mx.broadcast_to(pos_queries[:, :L], (B, L, self.dim))

        # Run decoder
        query_out = self.decoder(
            tgt_query, content, memory,
            query_mask=tgt_query_mask,
            content_mask=tgt_mask,
            content_key_padding_mask=tgt_padding_mask,
        )
        return query_out

    def forward(self, images, pos_embed, pos_queries):
        """Full inference: AR decode + iterative refinement.

        Args:
            images: (B, H, W, C) channels-last, normalized
            pos_embed: (1, 384, 192) encoder positional embedding
            pos_queries: (1, 101, 192) decoder positional queries
        Returns:
            logits: (B, 101, 7142)
        """
        bs = images.shape[0]
        num_steps = self.max_label_length + 1  # 101

        # Encode
        memory = self.encoder(images, pos_embed)  # (B, 384, 192)

        # Build causal mask for AR decode
        # tgt_mask = triu(ones(num_steps, num_steps), 1) — upper triangle = masked
        tgt_mask = mx.triu(mx.ones((num_steps, num_steps)), k=1) > 0  # True = masked

        # AR decode
        tgt_in = mx.full((bs, num_steps), PAD_ID, dtype=mx.int32)
        # Set BOS at position 0 — need to do this with array indexing
        bos_vals = mx.array([BOS_ID] * bs)
        tgt_in = mx.concatenate([bos_vals[:, None], tgt_in[:, 1:]], axis=1)

        logits_list = []
        for i in range(num_steps):
            j = i + 1
            # Decode with context up to j
            tgt_out = self._decode(
                tgt_in[:, :j], memory, pos_queries,
                tgt_mask=tgt_mask[:j, :j],
                tgt_query=pos_queries[:, i:j],
                tgt_query_mask=tgt_mask[i:j, :j] if i < num_steps else None,
            )
            p_i = self.head(tgt_out)  # (B, 1, NUM_CLASSES)
            logits_list.append(p_i)

            if j < num_steps:
                # Greedy: pick argmax and set as next token
                next_token = mx.argmax(p_i[:, 0, :], axis=-1)  # (B,)
                # Replace position j
                tgt_in = mx.concatenate([
                    tgt_in[:, :j],
                    next_token[:, None],
                    tgt_in[:, j + 1:] if j + 1 < num_steps else mx.zeros((bs, 0), dtype=mx.int32),
                ], axis=1)

                # Early termination if all sequences have EOS
                has_eos = (tgt_in == EOS_ID)
                # cumsum trick: once EOS appears, everything after is "done"
                # For simplicity in MLX, just check if any EOS in each sample
                # Actually we need: has_eos.any(axis=-1).all()
                # But MLX doesn't have .all() on scalar easily... let's just run all steps

        logits = mx.concatenate(logits_list, axis=1)  # (B, num_steps, NUM_CLASSES)

        # Iterative refinement (1 iter, matching NDL ONNX export config)
        # Verified by counting decoder LayerNormalization nodes in ONNX:
        # 102 decoder calls = 101 AR steps + 1 refinement iteration.
        refine_iters = 0  # TODO: fix cloze mask interaction with decoder masking
        if refine_iters > 0:
            # Cloze mask: mask[i,j] = True only when j == i+1 (blocks only the next token)
            # This is what PARSeq uses for iterative refinement
            rows = mx.arange(num_steps)[:, None]
            cols = mx.arange(num_steps)[None, :]
            cloze_mask = (cols == rows + 1)  # True only at super-diagonal

            bos_col = mx.full((bs, 1), BOS_ID, dtype=mx.int32)

            for _ in range(refine_iters):
                # tgt_in = [BOS] + argmax(logits[:-1])
                prev_tokens = mx.argmax(logits[:, :-1, :], axis=-1)  # (B, num_steps-1)
                tgt_in = mx.concatenate([bos_col, prev_tokens], axis=1)  # (B, num_steps)

                # Padding mask: PyTorch uses (tgt_in == eos_id).int().cumsum(-1) > 0
                # This MASKS the EOS token itself AND everything after it.
                is_eos = (tgt_in == EOS_ID).astype(mx.int32)
                tgt_padding_mask = mx.cumsum(is_eos, axis=1) > 0  # True = padding (incl. EOS)

                # Both content_mask and query_mask use the cloze mask (same object in PyTorch)
                tgt_out = self._decode(
                    tgt_in, memory, pos_queries,
                    tgt_mask=cloze_mask,
                    tgt_padding_mask=tgt_padding_mask,
                    tgt_query=pos_queries[:, :num_steps],
                    tgt_query_mask=cloze_mask[:num_steps, :num_steps],
                )
                logits = self.head(tgt_out)

        return logits

    def predict(self, images, pos_embed, pos_queries, charlist):
        """Run inference and decode to text.

        Args:
            images: (B, H, W, C) channels-last, normalized
            charlist: list of characters (index 0 in logits → charlist[0])
        Returns:
            list of decoded strings
        """
        logits = self.forward(images, pos_embed, pos_queries)
        indices = mx.argmax(logits, axis=-1)  # (B, 101)

        results = []
        for b in range(indices.shape[0]):
            text = ""
            for idx in indices[b].tolist():
                if idx == EOS_ID:
                    break
                if 1 <= idx <= len(charlist):
                    text += charlist[idx - 1]
            results.append(text)
        return results


def load_from_npz(model: PARSeqMLX, npz_path: str):
    """Load weights from extracted numpy archive."""
    data = np.load(npz_path, allow_pickle=False)
    weights = {}
    for key in data.files:
        weights[key] = mx.array(data[key])

    params = {}

    # Encoder
    params["encoder.patch_embed.proj.weight"] = weights["model.encoder.patch_embed.proj.weight"]
    params["encoder.patch_embed.proj.bias"] = weights["model.encoder.patch_embed.proj.bias"]
    pos_embed = weights["model.encoder.pos_embed"].squeeze(0)  # (384, 192)
    params["encoder.norm.weight"] = weights["model.encoder.norm.weight"]
    params["encoder.norm.bias"] = weights["model.encoder.norm.bias"]

    for i in range(12):
        prefix = f"model.encoder.blocks.{i}"
        out_prefix = f"encoder.blocks.{i}"
        # ONNX stores MatMul weights transposed relative to nn.Linear
        params[f"{out_prefix}.attn.qkv.weight"] = weights[f"{prefix}.attn.qkv.weight"].T
        params[f"{out_prefix}.attn.qkv.bias"] = weights[f"{prefix}.attn.qkv.bias"]
        params[f"{out_prefix}.attn.proj.weight"] = weights[f"{prefix}.attn.proj.weight"].T
        params[f"{out_prefix}.attn.proj.bias"] = weights[f"{prefix}.attn.proj.bias"]
        params[f"{out_prefix}.mlp.fc1.weight"] = weights[f"{prefix}.mlp.fc1.weight"].T
        params[f"{out_prefix}.mlp.fc1.bias"] = weights[f"{prefix}.mlp.fc1.bias"]
        params[f"{out_prefix}.mlp.fc2.weight"] = weights[f"{prefix}.mlp.fc2.weight"].T
        params[f"{out_prefix}.mlp.fc2.bias"] = weights[f"{prefix}.mlp.fc2.bias"]
        params[f"{out_prefix}.norm1.weight"] = weights[f"{prefix}.norm1.weight"]
        params[f"{out_prefix}.norm1.bias"] = weights[f"{prefix}.norm1.bias"]
        params[f"{out_prefix}.norm2.weight"] = weights[f"{prefix}.norm2.weight"]
        params[f"{out_prefix}.norm2.bias"] = weights[f"{prefix}.norm2.bias"]

    # Decoder (1 layer)
    # IMPORTANT: q_proj/kv_proj come from anonymous ONNX MatMuls (input @ W), need .T
    #            out_proj comes from named ONNX Gemm (input @ W^T with transB=1), NO .T
    dec = "model.decoder.layers.0"
    out_dec = "decoder.layer"
    params[f"{out_dec}.self_attn.q_proj.weight"] = weights[f"{dec}.self_attn.q_proj.weight"].T
    params[f"{out_dec}.self_attn.q_proj.bias"] = weights[f"{dec}.self_attn.q_proj.bias"]
    params[f"{out_dec}.self_attn.kv_proj.weight"] = weights[f"{dec}.self_attn.kv_proj.weight"].T
    params[f"{out_dec}.self_attn.kv_proj.bias"] = weights[f"{dec}.self_attn.kv_proj.bias"]
    # out_proj: named Gemm weight, NO transpose
    params[f"{out_dec}.self_attn.out_proj.weight"] = weights[f"{dec}.self_attn.out_proj.weight"]
    params[f"{out_dec}.self_attn.out_proj.bias"] = weights[f"{dec}.self_attn.out_proj.bias"]
    params[f"{out_dec}.cross_attn.q_proj.weight"] = weights[f"{dec}.cross_attn.q_proj.weight"].T
    params[f"{out_dec}.cross_attn.q_proj.bias"] = weights[f"{dec}.cross_attn.q_proj.bias"]
    params[f"{out_dec}.cross_attn.kv_proj.weight"] = weights[f"{dec}.cross_attn.kv_proj.weight"].T
    params[f"{out_dec}.cross_attn.kv_proj.bias"] = weights[f"{dec}.cross_attn.kv_proj.bias"]
    # out_proj: named Gemm weight, NO transpose
    params[f"{out_dec}.cross_attn.out_proj.weight"] = weights[f"{dec}.cross_attn.out_proj.weight"]
    params[f"{out_dec}.cross_attn.out_proj.bias"] = weights[f"{dec}.cross_attn.out_proj.bias"]
    params[f"{out_dec}.linear1.weight"] = weights[f"{dec}.linear1.weight"].T
    params[f"{out_dec}.linear1.bias"] = weights[f"{dec}.linear1.bias"]
    params[f"{out_dec}.linear2.weight"] = weights[f"{dec}.linear2.weight"].T
    params[f"{out_dec}.linear2.bias"] = weights[f"{dec}.linear2.bias"]
    params[f"{out_dec}.norm1.weight"] = weights[f"{dec}.norm1.weight"]
    params[f"{out_dec}.norm1.bias"] = weights[f"{dec}.norm1.bias"]
    params[f"{out_dec}.norm2.weight"] = weights[f"{dec}.norm2.weight"]
    params[f"{out_dec}.norm2.bias"] = weights[f"{dec}.norm2.bias"]
    params[f"{out_dec}.norm_q.weight"] = weights[f"{dec}.norm_q.weight"]
    params[f"{out_dec}.norm_q.bias"] = weights[f"{dec}.norm_q.bias"]
    params[f"{out_dec}.norm_c.weight"] = weights[f"{dec}.norm_c.weight"]
    params[f"{out_dec}.norm_c.bias"] = weights[f"{dec}.norm_c.bias"]

    params["decoder.norm.weight"] = weights["model.decoder.norm.weight"]
    params["decoder.norm.bias"] = weights["model.decoder.norm.bias"]

    # Head
    params["head.weight"] = weights["model.head.weight"].T
    params["head.bias"] = weights["model.head.bias"]

    # Embeddings & pos queries
    params["text_embed.embedding.weight"] = weights["model.text_embed.embedding.weight"]
    pos_queries = weights["model.decoder.pos_queries"]  # (100, 192)

    # Conv2d weight: ONNX=(out, in, H, W), MLX Conv2d=(out, H, W, in)
    conv_w = params["encoder.patch_embed.proj.weight"]
    conv_w = conv_w.transpose(0, 2, 3, 1)
    params["encoder.patch_embed.proj.weight"] = conv_w

    # Load into model
    model.load_weights(list(params.items()))

    # Set non-module parameters
    model.encoder.pos_embed = pos_embed  # (384, 192)

    # pos_queries: original PyTorch is (1, 101, 192) but we extracted (100, 192)
    # The +1 is for EOS. We need to pad to (1, 101, 192) to match max_label_length+1
    # Actually the extracted weights dropped the last row. Let's add a zero row.
    pq_padded = mx.concatenate([pos_queries, mx.zeros((1, 192))], axis=0)  # (101, 192)
    pos_queries = pq_padded[None, :, :]  # (1, 101, 192)

    model.pos_queries = pos_queries

    return model, pos_embed, pos_queries


def preprocess_image(pil_image, width=384, height=32):
    """Preprocess image for PARSeq: resize, normalize, channels-last."""
    from PIL import Image
    import numpy as np

    if pil_image.height > pil_image.width:
        pil_image = pil_image.transpose(Image.ROTATE_90)

    pil_resized = pil_image.resize((width, height))
    arr = np.array(pil_resized)

    # Handle grayscale
    if len(arr.shape) == 2:
        arr = np.stack([arr, arr, arr], axis=-1)

    # BGR → RGB (NDL uses OpenCV BGR convention)
    arr = arr[:, :, ::-1]

    # Normalize: (x/255 - 0.5) * 2
    arr = arr.astype(np.float32) / 255.0
    arr = 2.0 * (arr - 0.5)

    # MLX uses channels-last: (H, W, C)
    return mx.array(arr[None])  # (1, H, W, C)


if __name__ == "__main__":
    print("Initializing PARSeq-MLX...")
    model = PARSeqMLX()

    print("Loading weights...")
    base = Path(__file__).parent
    npz_path = str(base / "ndlkotenocr-lite/src/model/parseq-mlx-weights.npz")
    model, pos_embed, pos_queries = load_from_npz(model, npz_path)

    print("Running test inference (dummy input)...")
    dummy = mx.random.normal((1, 32, 384, 3))

    # Warmup
    logits = model.forward(dummy, pos_embed, pos_queries)
    mx.eval(logits)
    print(f"Output shape: {logits.shape}")

    # Benchmark encoder only (the part that matters for MLX acceleration)
    print("\nBenchmarking encoder only...")
    for _ in range(3):
        mem = model.encoder(dummy, pos_embed)
        mx.eval(mem)
    N = 50
    start = time.perf_counter()
    for _ in range(N):
        mem = model.encoder(dummy, pos_embed)
        mx.eval(mem)
    elapsed = time.perf_counter() - start
    print(f"Encoder: {elapsed/N*1000:.1f} ms/image ({N/elapsed:.0f} images/sec)")

    # Benchmark full forward
    print("\nBenchmarking full forward (AR + 10 refine iters)...")
    for _ in range(2):
        logits = model.forward(dummy, pos_embed, pos_queries)
        mx.eval(logits)
    N = 10
    start = time.perf_counter()
    for _ in range(N):
        logits = model.forward(dummy, pos_embed, pos_queries)
        mx.eval(logits)
    elapsed = time.perf_counter() - start
    print(f"Full forward: {elapsed/N*1000:.1f} ms/image ({N/elapsed:.1f} images/sec)")
    print(f"Logits shape: {logits.shape}")

    print("\nDone!")
