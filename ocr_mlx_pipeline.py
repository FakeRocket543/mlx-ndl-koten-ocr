#!/usr/bin/env python3
"""Fast OCR pipeline: RTMDet ONNX detection + MLX PARSeq recognition.

Replaces the original ndlkotenocr-lite pipeline with MLX-accelerated text recognition.
Detection stays on ONNX (788ms/page), recognition uses MLX batch (26ms for 20 crops).
Net result: ~3.7x speedup over all-ONNX pipeline.

Usage:
    python3 ocr_mlx_pipeline.py --sourcedir pages/bookname --output text/ndl-bookname
"""
import sys
sys.path.insert(0, 'ndlkotenocr-lite/src')

import os
import time
import json
import numpy as np
import mlx.core as mx
from pathlib import Path
from PIL import Image
from typing import List, Tuple
from yaml import safe_load

from rtmdet import RTMDet
from parseq_mlx import PARSeqMLX, load_from_npz, BOS_ID, EOS_ID


class MLXPARSeqRecognizer:
    """Drop-in replacement for PARSEQ class using MLX batch inference."""
    
    def __init__(self, weights_path: str, charlist: List[str], batch_size: int = 20):
        self.charlist = charlist
        self.batch_size = batch_size
        self.input_width = 384
        self.input_height = 32
        
        # Load MLX model
        self.model = PARSeqMLX()
        load_from_npz(self.model, weights_path)
        mx.eval(self.model.parameters())
        
        # Load positional embeddings
        data = np.load(weights_path)
        self.pos_embed = mx.array(data['model.encoder.pos_embed'])
        self.pos_queries = mx.array(data['model.decoder.pos_queries_init'])
        
    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """Match original PARSEQ preprocessing: resize, normalize to [-1,1]."""
        pil_image = Image.fromarray(img)
        if pil_image.height > pil_image.width:
            pil_image = pil_image.transpose(Image.ROTATE_90)
        pil_resized = pil_image.resize((self.input_width, self.input_height))
        resized = np.array(pil_resized)
        resized = resized[:, :, ::-1]  # RGB→BGR→RGB (original code does this)
        input_image = resized / 255.0
        input_image = 2.0 * (input_image - 0.5)  # normalize to [-1, 1]
        return input_image.astype(np.float32)  # (32, 384, 3) HWC for MLX
    
    def read(self, img: np.ndarray) -> str:
        """Single image recognition (for compatibility)."""
        if img is None:
            return ""
        preprocessed = self.preprocess(img)
        return self.read_batch([preprocessed])[0]
    
    def read_batch(self, images: List[np.ndarray]) -> List[str]:
        """Batch recognition using MLX non-AR decode."""
        if not images:
            return []
        
        # Stack into batch
        batch = mx.array(np.stack(images))  # (B, 32, 384, 3)
        bs = batch.shape[0]
        
        # Encode
        memory = self.model.encoder(batch, self.pos_embed)
        
        # Non-AR decode (all 101 positions at once, no mask)
        tgt_in = mx.full((bs, 1), BOS_ID, dtype=mx.int32)
        pq = mx.broadcast_to(self.pos_queries, (bs, 101, 192))
        tgt_out = self.model._decode(
            tgt_in, memory, self.pos_queries,
            tgt_mask=None,
            tgt_query=pq,
            tgt_query_mask=None,
        )
        logits = self.model.head(tgt_out)
        mx.eval(logits)
        
        # Decode to strings
        indices = np.array(mx.argmax(logits, axis=-1))  # (B, 101)
        results = []
        for b in range(bs):
            text = ""
            for idx in indices[b]:
                if idx == EOS_ID:
                    break
                if 1 <= idx <= len(self.charlist):
                    text += self.charlist[idx - 1]
            results.append(text)
        return results


def _nms(boxes, scores, iou_threshold=0.3):
    """Non-Maximum Suppression to remove overlapping detections."""
    if len(boxes) == 0:
        return []
    
    x1 = boxes[:, 0].astype(float)
    y1 = boxes[:, 1].astype(float)
    x2 = boxes[:, 2].astype(float)
    y2 = boxes[:, 3].astype(float)
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


def _dedup_lines(results, iou_threshold=0.5):
    """Remove duplicate text lines with high box overlap."""
    if len(results) <= 1:
        return results
    
    keep = []
    for i, r in enumerate(results):
        is_dup = False
        box_i = r['box']
        for j in range(len(keep)):
            box_j = keep[j]['box']
            # Compute IoU
            x1 = max(box_i[0], box_j[0])
            y1 = max(box_i[1], box_j[1])
            x2 = min(box_i[2], box_j[2])
            y2 = min(box_i[3], box_j[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
            area_j = (box_j[2] - box_j[0]) * (box_j[3] - box_j[1])
            iou = inter / (area_i + area_j - inter + 1e-6)
            if iou > iou_threshold:
                is_dup = True
                break
        if not is_dup:
            keep.append(r)
    return keep


def process_page(detector: RTMDet, recognizer: MLXPARSeqRecognizer, 
                 image_path: str) -> Tuple[str, List[dict]]:
    """Process a single page: detect text regions, recognize text."""
    
    # Load and detect
    pil_img = Image.open(image_path).convert('RGB')
    np_img = np.array(pil_img)
    
    # Detection
    detections = detector.detect(np_img)
    
    if not detections:
        return "", []
    
    # Apply NMS to remove overlapping boxes
    boxes_arr = np.array([d['box'] for d in detections])
    scores_arr = np.array([d['confidence'] for d in detections])
    keep_indices = _nms(boxes_arr, scores_arr, iou_threshold=0.3)
    detections = [detections[i] for i in keep_indices]
    
    # Crop text regions and preprocess
    crops = []
    valid_boxes = []
    for det in detections:
        box = det['box']
        x1, y1, x2, y2 = [int(c) for c in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(np_img.shape[1], x2), min(np_img.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = np_img[y1:y2, x1:x2]
        preprocessed = recognizer.preprocess(crop)
        crops.append(preprocessed)
        valid_boxes.append(box)
    
    if not crops:
        return "", []
    
    # Batch recognition
    texts = []
    for i in range(0, len(crops), recognizer.batch_size):
        batch = crops[i:i + recognizer.batch_size]
        batch_texts = recognizer.read_batch(batch)
        texts.extend(batch_texts)
    
    # Sort by reading order (top-to-bottom, right-to-left for Japanese vertical text)
    results = []
    for box, text in zip(valid_boxes, texts):
        if text:
            results.append({
                'box': [int(c) for c in box],
                'text': text,
            })
    
    # Simple reading order: sort by x descending (right to left) for vertical text
    results.sort(key=lambda r: -r['box'][0])
    
    # Remove duplicate lines (overlapping boxes with same/similar text)
    results = _dedup_lines(results, iou_threshold=0.5)
    
    full_text = '\n'.join(r['text'] for r in results)
    return full_text, results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="MLX-accelerated OCR pipeline")
    parser.add_argument("--sourcedir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    
    source_dir = Path(args.sourcedir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get images
    images = sorted([f for f in source_dir.iterdir() 
                     if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tiff', '.bmp')])
    if not images:
        print("No images found")
        return
    
    base_dir = Path(__file__).resolve().parent / 'ndlkotenocr-lite' / 'src'
    
    # Initialize detector
    detector = RTMDet(
        model_path=str(base_dir / 'model' / 'rtmdet-s-1280x1280.onnx'),
        class_mapping_path=str(base_dir / 'config' / 'ndl.yaml'),
        score_threshold=0.3,
        conf_thresold=0.3,
        iou_threshold=0.3,
        device='cpu',
    )
    
    # Initialize MLX recognizer
    with open(str(base_dir / 'config' / 'NDLmoji.yaml'), encoding='utf-8') as f:
        charlist = list(safe_load(f)['model']['charset_train'])
    
    recognizer = MLXPARSeqRecognizer(
        weights_path=str(base_dir / 'model' / 'parseq-mlx-weights.npz'),
        charlist=charlist,
        batch_size=args.batch_size,
    )
    
    print(f"Processing {len(images)} images from {source_dir}")
    t_start = time.time()
    
    for i, img_path in enumerate(images):
        t0 = time.time()
        text, results = process_page(detector, recognizer, str(img_path))
        elapsed = time.time() - t0
        
        # Save outputs
        stem = img_path.stem
        # Text file
        with open(output_dir / f"{stem}.txt", 'w', encoding='utf-8') as f:
            f.write(text)
        # JSON with boxes
        with open(output_dir / f"{stem}.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1}/{len(images)}] {stem} ({elapsed:.2f}s, {len(results)} lines)")
    
    total_time = time.time() - t_start
    print(f"\nDone: {len(images)} pages in {total_time:.1f}s ({len(images)/total_time:.1f} pages/s)")


if __name__ == "__main__":
    main()
