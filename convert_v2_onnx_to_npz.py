#!/usr/bin/env python3
"""Convert NDL OCR-Lite v2 PARSeq ONNX -> canonical NPZ for parseq_mlx.py.

v2 ONNX (24x256-30 / 24x384-50 / 24x768-100) keeps the same ViT-tiny encoder +
1-layer two-stream decoder as v1, but exports decoder MatMul weights and biases
as anonymous `onnx::*` initializers. This maps them back to canonical names.
"""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper


def convert(onnx_path: str, npz_path: str):
    g = onnx.load(onnx_path).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    out = {k: v for k, v in init.items() if not k.startswith('onnx::')}

    # Anonymous decoder/head MatMul weights -> canonical names (by node path)
    matmul_map = {
        '/decoder/layers.0/self_attn/MatMul': 'model.decoder.layers.0.self_attn.q_proj.weight',
        '/decoder/layers.0/self_attn/MatMul_1': 'model.decoder.layers.0.self_attn.kv_proj.weight',
        '/decoder/layers.0/cross_attn/MatMul': 'model.decoder.layers.0.cross_attn.q_proj.weight',
        '/decoder/layers.0/cross_attn/MatMul_1': 'model.decoder.layers.0.cross_attn.kv_proj.weight',
        '/decoder/layers.0/linear1/MatMul': 'model.decoder.layers.0.linear1.weight',
        '/decoder/layers.0/linear2/MatMul': 'model.decoder.layers.0.linear2.weight',
        '/head/MatMul': 'model.head.weight',
    }
    for n in g.node:
        if n.op_type != 'MatMul':
            continue
        target = matmul_map.get(n.name)
        if target is None and '/encoder/blocks/blocks.' in n.name:
            parts = n.name.strip('/').split('/')
            # ['encoder','blocks','blocks.0','attn','qkv','MatMul']
            if len(parts) >= 6:
                target = f"model.encoder.{parts[2]}.{parts[3]}.{parts[4]}.weight"
        if target:
            for inp in n.input:
                if inp in init and inp.startswith('onnx::MatMul'):
                    out[target] = init[inp]

    # Anonymous 1D biases in graph order: q, kv, cross_q, cross_kv
    add_bias = sorted([(k, v) for k, v in init.items()
                       if k.startswith('onnx::Add') and len(v.shape) == 1],
                      key=lambda x: int(x[0].split('_')[-1]))
    bias_names = [
        'model.decoder.layers.0.self_attn.q_proj.bias',
        'model.decoder.layers.0.self_attn.kv_proj.bias',
        'model.decoder.layers.0.cross_attn.q_proj.bias',
        'model.decoder.layers.0.cross_attn.kv_proj.bias',
    ]
    assert len(add_bias) == len(bias_names), add_bias
    for (_, v), name in zip(add_bias, bias_names):
        out[name] = v

    # pos_queries: anonymous Expand initializer of shape (1, steps, 192)
    pq = [(k, v) for k, v in init.items()
          if k.startswith('onnx::Expand') and v.ndim == 3 and v.shape[0] == 1 and v.shape[2] == 192]
    assert len(pq) == 1, pq
    pq_arr = pq[0][1]
    out['model.decoder.pos_queries_init'] = pq_arr          # (1, steps, 192)
    out['model.decoder.pos_queries'] = pq_arr[0, :-1, :]    # (steps-1, 192)

    np.savez(npz_path, **out)
    print(f'converted {Path(onnx_path).name} -> {Path(npz_path).name}: {len(out)} tensors, pos_queries={pq_arr.shape}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx')
    ap.add_argument('npz')
    a = ap.parse_args()
    convert(a.onnx, a.npz)
