"""NDL TrOCR (kotenseki-trocr-honkoku-ver2) ported to MLX.

Architecture:
  Encoder: ViT-base (768 dim, 12 layers, 12 heads, patch=16, image=384×384)
  Bridge:  Linear(768 → 256)
  Decoder: RoBERTa-small (256 dim, 12 layers, 4 heads, vocab=5000)
  
Total: ~99M params. Trained on 52万行 古典籍 OCR data (みんなで翻刻).
"""

import math
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from typing import Optional, Tuple


# ============ Encoder (ViT-base) ============

class ViTPatchEmbedding(nn.Module):
    def __init__(self, dim=768, patch_size=16, in_chans=3):
        super().__init__()
        self.projection = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)
    
    def __call__(self, x):
        # x: (B, H, W, C) channels-last for MLX
        x = self.projection(x)  # (B, H', W', dim)
        B, H, W, C = x.shape
        x = x.reshape(B, H * W, C)  # (B, num_patches, dim)
        return x


class ViTSelfAttention(nn.Module):
    def __init__(self, dim=768, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
    
    def __call__(self, x):
        B, N, C = x.shape
        q = self.query(x).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.key(x).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.value(x).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(0, 1, 3, 2)) * scale
        attn = mx.softmax(attn, axis=-1)
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, N, C)
        return x


class ViTAttention(nn.Module):
    def __init__(self, dim=768, num_heads=12):
        super().__init__()
        self.attention = ViTSelfAttention(dim, num_heads)
        self.output = ViTAttentionOutput(dim)
    
    def __call__(self, x):
        attn_out = self.attention(x)
        return self.output(attn_out)


class ViTAttentionOutput(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dense = nn.Linear(dim, dim)
    
    def __call__(self, x):
        return self.dense(x)


class ViTLayer(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_dim=3072):
        super().__init__()
        self.attention = ViTAttention(dim, num_heads)
        self.layernorm_before = nn.LayerNorm(dim)
        self.layernorm_after = nn.LayerNorm(dim)
        self.intermediate = nn.Linear(dim, mlp_dim)
        self.output_dense = nn.Linear(mlp_dim, dim)
    
    def __call__(self, x):
        # Pre-norm style (ViT uses post-norm actually, but let's check)
        # HuggingFace ViT uses: x + attn(LN(x)) pattern? No - it's LN after.
        # Actually HuggingFace ViTLayer: residual + attention, then LN
        h = self.attention(x)
        x = self.layernorm_before(x + h)  # post-norm: LN(x + attn(x))
        h = self.output_dense(nn.gelu(self.intermediate(x)))
        x = self.layernorm_after(x + h)
        return x


class ViTEncoder(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_dim=3072, num_layers=12):
        super().__init__()
        self.layer = [ViTLayer(dim, num_heads, mlp_dim) for _ in range(num_layers)]
    
    def __call__(self, x):
        for layer in self.layer:
            x = layer(x)
        return x


class ViTEmbeddings(nn.Module):
    def __init__(self, dim=768, patch_size=16, in_chans=3, num_positions=577):
        super().__init__()
        self.patch_embeddings = ViTPatchEmbedding(dim, patch_size, in_chans)
        # cls_token and position_embeddings loaded as buffers
    
    def __call__(self, x, cls_token, position_embeddings):
        B = x.shape[0]
        patch_embeds = self.patch_embeddings(x)  # (B, 576, 768)
        cls_tokens = mx.broadcast_to(cls_token, (B, 1, cls_token.shape[-1]))
        x = mx.concatenate([cls_tokens, patch_embeds], axis=1)  # (B, 577, 768)
        x = x + position_embeddings
        return x


class ViTModel(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_dim=3072, num_layers=12, 
                 patch_size=16, in_chans=3):
        super().__init__()
        self.embeddings = ViTEmbeddings(dim, patch_size, in_chans)
        self.encoder = ViTEncoder(dim, num_heads, mlp_dim, num_layers)
        self.layernorm = nn.LayerNorm(dim)
    
    def __call__(self, pixel_values, cls_token, position_embeddings):
        x = self.embeddings(pixel_values, cls_token, position_embeddings)
        x = self.encoder(x)
        x = self.layernorm(x)
        return x


# ============ Decoder (RoBERTa-small with cross-attention) ============

class RoBERTaSelfAttention(nn.Module):
    def __init__(self, dim=256, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
    
    def __call__(self, hidden_states, attention_mask=None, past_key_value=None):
        B, N, C = hidden_states.shape
        q = self.query(hidden_states).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.key(hidden_states).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.value(hidden_states).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(0, 1, 3, 2)) * scale
        
        if attention_mask is not None:
            attn = attn + attention_mask
        
        attn = mx.softmax(attn, axis=-1)
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, N, C)
        return x


class RoBERTaCrossAttention(nn.Module):
    """Cross-attention: query from decoder, key/value from encoder."""
    def __init__(self, dim=256, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
    
    def __call__(self, hidden_states, encoder_hidden_states):
        B, Nq, C = hidden_states.shape
        Nkv = encoder_hidden_states.shape[1]
        
        q = self.query(hidden_states).reshape(B, Nq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.key(encoder_hidden_states).reshape(B, Nkv, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.value(encoder_hidden_states).reshape(B, Nkv, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(0, 1, 3, 2)) * scale
        attn = mx.softmax(attn, axis=-1)
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, Nq, C)
        return x


class RoBERTaDecoderLayer(nn.Module):
    def __init__(self, dim=256, num_heads=4, mlp_dim=768):
        super().__init__()
        # Self-attention
        self.attention = type('', (), {})()  # namespace
        self.attention.self = RoBERTaSelfAttention(dim, num_heads)
        self.attention.output = type('', (), {})()
        self.attention.output.dense = nn.Linear(dim, dim)
        self.attention.output.LayerNorm = nn.LayerNorm(dim)
        
        # Cross-attention
        self.crossattention = type('', (), {})()
        self.crossattention.self = RoBERTaCrossAttention(dim, num_heads)
        self.crossattention.output = type('', (), {})()
        self.crossattention.output.dense = nn.Linear(dim, dim)
        self.crossattention.output.LayerNorm = nn.LayerNorm(dim)
        
        # FFN
        self.intermediate = type('', (), {})()
        self.intermediate.dense = nn.Linear(dim, mlp_dim)
        self.output = type('', (), {})()
        self.output.dense = nn.Linear(mlp_dim, dim)
        self.output.LayerNorm = nn.LayerNorm(dim)
    
    def __call__(self, hidden_states, encoder_hidden_states, attention_mask=None):
        # Self-attention + residual + LN
        self_attn_out = self.attention.self(hidden_states, attention_mask)
        self_attn_out = self.attention.output.dense(self_attn_out)
        hidden_states = self.attention.output.LayerNorm(hidden_states + self_attn_out)
        
        # Cross-attention + residual + LN
        cross_attn_out = self.crossattention.self(hidden_states, encoder_hidden_states)
        cross_attn_out = self.crossattention.output.dense(cross_attn_out)
        hidden_states = self.crossattention.output.LayerNorm(hidden_states + cross_attn_out)
        
        # FFN + residual + LN
        ffn_out = nn.gelu(self.intermediate.dense(hidden_states))
        ffn_out = self.output.dense(ffn_out)
        hidden_states = self.output.LayerNorm(hidden_states + ffn_out)
        
        return hidden_states


class RoBERTaDecoder(nn.Module):
    def __init__(self, dim=256, num_heads=4, mlp_dim=768, num_layers=12, 
                 vocab_size=5000, max_position=130):
        super().__init__()
        self.embeddings = type('', (), {})()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, dim)
        self.embeddings.position_embeddings = nn.Embedding(max_position, dim)
        self.embeddings.token_type_embeddings = nn.Embedding(2, dim)
        self.embeddings.LayerNorm = nn.LayerNorm(dim)
        
        self.encoder = type('', (), {})()
        self.encoder.layer = [RoBERTaDecoderLayer(dim, num_heads, mlp_dim) for _ in range(num_layers)]
    
    def __call__(self, input_ids, encoder_hidden_states, attention_mask=None):
        B, N = input_ids.shape
        
        # Embeddings
        positions = mx.arange(N)[None, :]  # (1, N)
        word_emb = self.embeddings.word_embeddings(input_ids)
        pos_emb = self.embeddings.position_embeddings(positions + 2)  # RoBERTa offset=2
        tok_type_emb = self.embeddings.token_type_embeddings(mx.zeros((B, N), dtype=mx.int32))
        hidden_states = self.embeddings.LayerNorm(word_emb + pos_emb + tok_type_emb)
        
        # Causal mask for autoregressive decoding
        if attention_mask is None:
            causal_mask = mx.triu(mx.full((N, N), -1e9), k=1)
            attention_mask = causal_mask[None, None, :, :]  # (1, 1, N, N)
        
        # Decoder layers
        for layer in self.encoder.layer:
            hidden_states = layer(hidden_states, encoder_hidden_states, attention_mask)
        
        return hidden_states


class LMHead(nn.Module):
    def __init__(self, dim=256, vocab_size=5000):
        super().__init__()
        self.dense = nn.Linear(dim, dim)
        self.layer_norm = nn.LayerNorm(dim)
        self.decoder = nn.Linear(dim, vocab_size)
    
    def __call__(self, x):
        x = nn.gelu(self.dense(x))
        x = self.layer_norm(x)
        x = self.decoder(x)
        return x


# ============ Full TrOCR Model ============

class TrOCRMLX(nn.Module):
    """NDL TrOCR ported to MLX."""
    
    def __init__(self, enc_dim=768, dec_dim=256, enc_heads=12, dec_heads=4,
                 enc_layers=12, dec_layers=12, enc_mlp=3072, dec_mlp=768,
                 vocab_size=5000, max_position=130, patch_size=16):
        super().__init__()
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        
        # Encoder
        self.encoder = ViTModel(enc_dim, enc_heads, enc_mlp, enc_layers, patch_size)
        
        # Bridge
        self.enc_to_dec_proj = nn.Linear(enc_dim, dec_dim)
        
        # Decoder
        self.decoder = RoBERTaDecoder(dec_dim, dec_heads, dec_mlp, dec_layers, 
                                      vocab_size, max_position)
        
        # LM Head
        self.lm_head = LMHead(dec_dim, vocab_size)
    
    def encode(self, pixel_values, cls_token, position_embeddings):
        """Encode image → projected encoder hidden states."""
        enc_out = self.encoder(pixel_values, cls_token, position_embeddings)
        enc_out = self.enc_to_dec_proj(enc_out)  # (B, 577, 256)
        return enc_out
    
    def decode(self, input_ids, encoder_hidden_states, attention_mask=None):
        """Decode token IDs given encoder output."""
        dec_out = self.decoder(input_ids, encoder_hidden_states, attention_mask)
        logits = self.lm_head(dec_out)
        return logits
    
    def generate_greedy(self, pixel_values, cls_token, position_embeddings,
                        bos_token_id=2, eos_token_id=3, max_length=100):
        """Greedy autoregressive generation."""
        enc_out = self.encode(pixel_values, cls_token, position_embeddings)
        
        B = pixel_values.shape[0]
        input_ids = mx.full((B, 1), bos_token_id, dtype=mx.int32)
        
        for _ in range(max_length - 1):
            logits = self.decode(input_ids, enc_out)
            next_token = mx.argmax(logits[:, -1:, :], axis=-1)  # (B, 1)
            input_ids = mx.concatenate([input_ids, next_token], axis=1)
            
            # Check if all sequences have EOS
            if (next_token == eos_token_id).all():
                break
        
        return input_ids


def load_trocr_from_pytorch(model: TrOCRMLX, pt_path: str):
    """Load PyTorch state dict into MLX model."""
    import torch
    state = torch.load(pt_path, map_location='cpu', weights_only=True)
    
    params = {}
    
    # === Encoder ===
    # Patch embedding
    w = state['encoder.embeddings.patch_embeddings.projection.weight'].numpy()
    # PyTorch Conv2d: (out, in, kH, kW) → MLX Conv2d: (out, kH, kW, in)
    params['encoder.embeddings.patch_embeddings.projection.weight'] = mx.array(w.transpose(0, 2, 3, 1))
    params['encoder.embeddings.patch_embeddings.projection.bias'] = mx.array(
        state['encoder.embeddings.patch_embeddings.projection.bias'].numpy())
    
    # Encoder layers
    for i in range(12):
        prefix_pt = f'encoder.encoder.layer.{i}'
        prefix_mx = f'encoder.encoder.layer.{i}'
        
        # Self-attention (no bias in ViT QKV)
        for proj in ['query', 'key', 'value']:
            params[f'{prefix_mx}.attention.attention.{proj}.weight'] = mx.array(
                state[f'{prefix_pt}.attention.attention.{proj}.weight'].numpy().T)
        
        # Attention output
        params[f'{prefix_mx}.attention.output.dense.weight'] = mx.array(
            state[f'{prefix_pt}.attention.output.dense.weight'].numpy().T)
        params[f'{prefix_mx}.attention.output.dense.bias'] = mx.array(
            state[f'{prefix_pt}.attention.output.dense.bias'].numpy())
        
        # LayerNorms
        params[f'{prefix_mx}.layernorm_before.weight'] = mx.array(
            state[f'{prefix_pt}.layernorm_before.weight'].numpy())
        params[f'{prefix_mx}.layernorm_before.bias'] = mx.array(
            state[f'{prefix_pt}.layernorm_before.bias'].numpy())
        params[f'{prefix_mx}.layernorm_after.weight'] = mx.array(
            state[f'{prefix_pt}.layernorm_after.weight'].numpy())
        params[f'{prefix_mx}.layernorm_after.bias'] = mx.array(
            state[f'{prefix_pt}.layernorm_after.bias'].numpy())
        
        # FFN
        params[f'{prefix_mx}.intermediate.weight'] = mx.array(
            state[f'{prefix_pt}.intermediate.dense.weight'].numpy().T)
        params[f'{prefix_mx}.intermediate.bias'] = mx.array(
            state[f'{prefix_pt}.intermediate.dense.bias'].numpy())
        params[f'{prefix_mx}.output_dense.weight'] = mx.array(
            state[f'{prefix_pt}.output.dense.weight'].numpy().T)
        params[f'{prefix_mx}.output_dense.bias'] = mx.array(
            state[f'{prefix_pt}.output.dense.bias'].numpy())
    
    # Encoder final LN
    params['encoder.layernorm.weight'] = mx.array(state['encoder.layernorm.weight'].numpy())
    params['encoder.layernorm.bias'] = mx.array(state['encoder.layernorm.bias'].numpy())
    
    # === Bridge ===
    params['enc_to_dec_proj.weight'] = mx.array(state['enc_to_dec_proj.weight'].numpy().T)
    params['enc_to_dec_proj.bias'] = mx.array(state['enc_to_dec_proj.bias'].numpy())
    
    # === Decoder ===
    # Embeddings
    params['decoder.embeddings.word_embeddings.weight'] = mx.array(
        state['decoder.roberta.embeddings.word_embeddings.weight'].numpy())
    params['decoder.embeddings.position_embeddings.weight'] = mx.array(
        state['decoder.roberta.embeddings.position_embeddings.weight'].numpy())
    params['decoder.embeddings.token_type_embeddings.weight'] = mx.array(
        state['decoder.roberta.embeddings.token_type_embeddings.weight'].numpy())
    params['decoder.embeddings.LayerNorm.weight'] = mx.array(
        state['decoder.roberta.embeddings.LayerNorm.weight'].numpy())
    params['decoder.embeddings.LayerNorm.bias'] = mx.array(
        state['decoder.roberta.embeddings.LayerNorm.bias'].numpy())
    
    # Decoder layers
    for i in range(12):
        prefix_pt = f'decoder.roberta.encoder.layer.{i}'
        prefix_mx = f'decoder.encoder.layer.{i}'
        
        # Self-attention
        for proj in ['query', 'key', 'value']:
            params[f'{prefix_mx}.attention.self.{proj}.weight'] = mx.array(
                state[f'{prefix_pt}.attention.self.{proj}.weight'].numpy().T)
            params[f'{prefix_mx}.attention.self.{proj}.bias'] = mx.array(
                state[f'{prefix_pt}.attention.self.{proj}.bias'].numpy())
        params[f'{prefix_mx}.attention.output.dense.weight'] = mx.array(
            state[f'{prefix_pt}.attention.output.dense.weight'].numpy().T)
        params[f'{prefix_mx}.attention.output.dense.bias'] = mx.array(
            state[f'{prefix_pt}.attention.output.dense.bias'].numpy())
        params[f'{prefix_mx}.attention.output.LayerNorm.weight'] = mx.array(
            state[f'{prefix_pt}.attention.output.LayerNorm.weight'].numpy())
        params[f'{prefix_mx}.attention.output.LayerNorm.bias'] = mx.array(
            state[f'{prefix_pt}.attention.output.LayerNorm.bias'].numpy())
        
        # Cross-attention
        for proj in ['query', 'key', 'value']:
            params[f'{prefix_mx}.crossattention.self.{proj}.weight'] = mx.array(
                state[f'{prefix_pt}.crossattention.self.{proj}.weight'].numpy().T)
            params[f'{prefix_mx}.crossattention.self.{proj}.bias'] = mx.array(
                state[f'{prefix_pt}.crossattention.self.{proj}.bias'].numpy())
        params[f'{prefix_mx}.crossattention.output.dense.weight'] = mx.array(
            state[f'{prefix_pt}.crossattention.output.dense.weight'].numpy().T)
        params[f'{prefix_mx}.crossattention.output.dense.bias'] = mx.array(
            state[f'{prefix_pt}.crossattention.output.dense.bias'].numpy())
        params[f'{prefix_mx}.crossattention.output.LayerNorm.weight'] = mx.array(
            state[f'{prefix_pt}.crossattention.output.LayerNorm.weight'].numpy())
        params[f'{prefix_mx}.crossattention.output.LayerNorm.bias'] = mx.array(
            state[f'{prefix_pt}.crossattention.output.LayerNorm.bias'].numpy())
        
        # FFN
        params[f'{prefix_mx}.intermediate.dense.weight'] = mx.array(
            state[f'{prefix_pt}.intermediate.dense.weight'].numpy().T)
        params[f'{prefix_mx}.intermediate.dense.bias'] = mx.array(
            state[f'{prefix_pt}.intermediate.dense.bias'].numpy())
        params[f'{prefix_mx}.output.dense.weight'] = mx.array(
            state[f'{prefix_pt}.output.dense.weight'].numpy().T)
        params[f'{prefix_mx}.output.dense.bias'] = mx.array(
            state[f'{prefix_pt}.output.dense.bias'].numpy())
        params[f'{prefix_mx}.output.LayerNorm.weight'] = mx.array(
            state[f'{prefix_pt}.output.LayerNorm.weight'].numpy())
        params[f'{prefix_mx}.output.LayerNorm.bias'] = mx.array(
            state[f'{prefix_pt}.output.LayerNorm.bias'].numpy())
    
    # LM Head
    params['lm_head.dense.weight'] = mx.array(state['decoder.lm_head.dense.weight'].numpy().T)
    params['lm_head.dense.bias'] = mx.array(state['decoder.lm_head.dense.bias'].numpy())
    params['lm_head.layer_norm.weight'] = mx.array(state['decoder.lm_head.layer_norm.weight'].numpy())
    params['lm_head.layer_norm.bias'] = mx.array(state['decoder.lm_head.layer_norm.bias'].numpy())
    params['lm_head.decoder.weight'] = mx.array(state['decoder.lm_head.decoder.weight'].numpy().T)
    params['lm_head.decoder.bias'] = mx.array(state['decoder.lm_head.decoder.bias'].numpy())
    
    # Buffers (not model params, stored separately)
    cls_token = mx.array(state['encoder.embeddings.cls_token'].numpy())
    position_embeddings = mx.array(state['encoder.embeddings.position_embeddings'].numpy())
    
    # Apply params
    model.load_weights(list(params.items()))
    
    return cls_token, position_embeddings


if __name__ == '__main__':
    import time
    
    print("Loading TrOCR MLX model...")
    model = TrOCRMLX()
    
    pt_path = 'ndlkotenocr_cli/src/text_kotenseki_recognition/model-ver2/kotenseki-trocr-honkoku-ver2/pytorch_model.bin'
    cls_token, pos_embeddings = load_trocr_from_pytorch(model, pt_path)
    mx.eval(model.parameters())
    print(f"Loaded. cls_token={cls_token.shape}, pos_embed={pos_embeddings.shape}")
    
    # Test with dummy input
    dummy_img = mx.zeros((1, 384, 384, 3))
    
    t0 = time.perf_counter()
    enc_out = model.encode(dummy_img, cls_token, pos_embeddings)
    mx.eval(enc_out)
    t_enc = time.perf_counter() - t0
    print(f"Encoder: {enc_out.shape}, {t_enc*1000:.1f}ms")
    
    # Test decode
    input_ids = mx.array([[2]])  # BOS
    t0 = time.perf_counter()
    logits = model.decode(input_ids, enc_out)
    mx.eval(logits)
    t_dec = time.perf_counter() - t0
    print(f"Decode 1 step: {logits.shape}, {t_dec*1000:.1f}ms")
    
    # Test generate
    t0 = time.perf_counter()
    output_ids = model.generate_greedy(dummy_img, cls_token, pos_embeddings)
    mx.eval(output_ids)
    t_gen = time.perf_counter() - t0
    print(f"Generate: {output_ids.shape}, {t_gen*1000:.1f}ms")
    print(f"Output tokens: {output_ids[0].tolist()[:20]}")
