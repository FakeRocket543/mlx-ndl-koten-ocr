#!/usr/bin/env python3
"""MLX port of NDL OCR-Lite v2 PARSeq recognizers (3-tier cascade).

Converted from v2 ONNX via convert_v2_onnx_to_npz.py. Same ViT-tiny + 1-layer
two-stream decoder as parseq_mlx.py, with configurable input size (24x256/384/768)
and decode steps (30/50/100). License: CC BY 4.0 (see NOTICE.md).
"""
import sys
from pathlib import Path
from typing import List
import cv2
import mlx.core as mx
import numpy as np
from yaml import safe_load

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from parseq_mlx import PARSeqMLX, load_from_npz, BOS_ID, EOS_ID


class MLXPARSeqV2Recognizer:
    def __init__(self, weights_path: str, charlist: List[str], input_width: int,
                 num_steps: int, batch_size: int = 20):
        self.charlist = charlist
        self.input_width = input_width
        self.input_height = 24
        self.num_steps = num_steps
        self.batch_size = batch_size
        self.model = PARSeqMLX(max_label_length=num_steps - 1)
        load_from_npz(self.model, weights_path)
        mx.eval(self.model.parameters())
        data = np.load(weights_path)
        self.pos_embed = mx.array(data['model.encoder.pos_embed'])
        self.pos_queries = mx.array(data['model.decoder.pos_queries_init'])

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """Match NDL OCR-Lite v2 parseq.py preprocess exactly."""
        h, w = img.shape[:2]
        if h > w * 0.8:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        resized = cv2.resize(img, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(resized[:, :, ::-1]).astype(np.float32)  # BGR->RGB
        x /= 127.5
        x -= 1.0
        return x  # (24, W, 3) HWC

    def read(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ""
        return self.read_batch([self.preprocess(img)])[0]

    def read_batch(self, images: List[np.ndarray]) -> List[str]:
        """AR decode matching NDL OCR-Lite v2 ONNX graph (step-by-step causal)."""
        if not images:
            return []
        batch = mx.array(np.stack(images))
        bs = batch.shape[0]
        memory = self.model.encoder(batch, self.pos_embed)
        tgt = mx.full((bs, self.num_steps), 7143, dtype=mx.int32)  # PAD_ID
        tgt = mx.concatenate([mx.full((bs, 1), BOS_ID, dtype=mx.int32), tgt[:, 1:]], axis=1)
        null_ctx = self.model.text_embed(tgt[:, :1])  # (B,1,192)

        for i in range(self.num_steps):
            L = i + 1
            causal = mx.triu(mx.ones((L, L)), k=1) > 0  # True = masked (future)
            content_emb = self.model.text_embed(tgt[:, 1:L])
            content = mx.concatenate([null_ctx, self.pos_queries[:, :L - 1] + content_emb], axis=1)
            query = self.pos_queries[:, :L]
            q_out = self.model.decoder(query, content, memory,
                                       query_mask=causal, content_mask=causal)
            logits = self.model.head(q_out[:, -1, :])
            mx.eval(logits)
            nxt = mx.argmax(logits, axis=-1).astype(mx.int32)
            tgt = mx.concatenate([tgt[:, :L], nxt[:, None], tgt[:, L + 1:]], axis=1)

        indices = np.array(tgt[:, 1:])
        out = []
        for b in range(bs):
            text = ""
            for idx in indices[b]:
                if idx == EOS_ID:
                    break
                if 1 <= idx <= len(self.charlist):
                    text += self.charlist[idx - 1]
            out.append(text.replace(" 、", "、").replace(" 。", "。"))
        return out


def load_v2_models(model_dir: str | Path = None, batch_size: int = 20):
    model_dir = Path(model_dir or BASE / 'ndlkotenocr-lite' / 'src' / 'model')
    charlist = list(safe_load(open(BASE / '.venv-ndlocr2/lib/python3.12/site-packages/config/NDLmoji.yaml',
                                   encoding='utf-8'))['model']['charset_train'])
    return {
        steps: MLXPARSeqV2Recognizer(str(model_dir / f'parseq-v2-24x{w}-{steps}-mlx.npz'),
                                     charlist, w, steps, batch_size)
        for w, steps in [(256, 31), (384, 51), (768, 101)]
    }
