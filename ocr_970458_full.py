#!/usr/bin/env python3
"""Full-book OCR for NDL pid 970458 仏蘭西料理全書 (2,024 pages).

Engine: RTMDet ONNX detection + MLX PARSeq recognition (NDL古典籍 OCR MLX 版).
Renders PDF pages in-memory at 150 dpi via PyMuPDF; saves per-page .txt + .json.
Resumable: skips pages whose .txt already exists and is non-empty.

Usage:
    ~/projets/mlx-tesseract/.venv/bin/python ocr_970458_full.py \
        --pdf /path/to/970458.pdf --out ~/projets/alimeniverse-ocr/970458-full
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pymupdf
from yaml import safe_load

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'ndlkotenocr-lite' / 'src'))

from rtmdet import RTMDet
from ocr_mlx_pipeline import MLXPARSeqRecognizer, _nms, _dedup_lines


def process_np(detector, recognizer, np_img):
    detections = detector.detect(np_img)
    if not detections:
        return "", []
    boxes_arr = np.array([d['box'] for d in detections])
    scores_arr = np.array([d['confidence'] for d in detections])
    keep = _nms(boxes_arr, scores_arr, iou_threshold=0.3)
    detections = [detections[i] for i in keep]

    crops, valid = [], []
    conf_by_box = {}
    for det in detections:
        x1, y1, x2, y2 = [int(c) for c in det['box']]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(np_img.shape[1], x2), min(np_img.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = np_img[y1:y2, x1:x2]
        crops.append(recognizer.preprocess(crop))
        valid.append([x1, y1, x2, y2])
        conf_by_box[(x1, y1, x2, y2)] = float(det['confidence'])
    if not crops:
        return "", []

    texts = []
    for i in range(0, len(crops), recognizer.batch_size):
        texts.extend(recognizer.read_batch(crops[i:i + recognizer.batch_size]))

    results = []
    for box, text in zip(valid, texts):
        if text:
            results.append({'box': box, 'text': text,
                            'conf': round(conf_by_box.get(tuple(box), 0.0), 4)})
    # vertical Japanese: right-to-left lines
    results.sort(key=lambda r: -r['box'][0])
    results = _dedup_lines(results, iou_threshold=0.5)
    return '\n'.join(r['text'] for r in results), results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dpi', type=int, default=150)
    ap.add_argument('--start', type=int, default=1)
    ap.add_argument('--end', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=20)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = BASE / 'ndlkotenocr-lite' / 'src'

    print('Loading RTMDet...', flush=True)
    detector = RTMDet(
        model_path=str(src / 'model' / 'rtmdet-s-1280x1280.onnx'),
        class_mapping_path=str(src / 'config' / 'ndl.yaml'),
        score_threshold=0.3, conf_thresold=0.3, iou_threshold=0.3, device='cpu',
    )
    with open(str(src / 'config' / 'NDLmoji.yaml'), encoding='utf-8') as f:
        charlist = list(safe_load(f)['model']['charset_train'])
    recognizer = MLXPARSeqRecognizer(
        weights_path=str(src / 'model' / 'parseq-mlx-weights.npz'),
        charlist=charlist, batch_size=args.batch_size,
    )
    print('Models loaded.', flush=True)

    doc = pymupdf.open(args.pdf)
    total = len(doc)
    end = args.end or total
    matrix = pymupdf.Matrix(args.dpi / 72.0, args.dpi / 72.0)
    print(f'PDF {args.pdf}: {total} pages, rendering {args.start}..{end} @ {args.dpi}dpi', flush=True)

    t0 = time.time()
    done = skipped = 0
    for pno in range(args.start, min(end, total) + 1):
        stem = f'p-{pno:04d}'
        txt_path, json_path = out / f'{stem}.txt', out / f'{stem}.json'
        if txt_path.exists() and txt_path.stat().st_size > 0 and json_path.exists():
            skipped += 1
            continue
        pix = doc[pno - 1].get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        t = time.time()
        text, results = process_np(detector, recognizer, img)
        txt_path.write_text(text, encoding='utf-8')
        json_path.write_text(json.dumps({'page': pno, 'lines': results}, ensure_ascii=False), encoding='utf-8')
        done += 1
        el = time.time() - t
        if done % 25 == 0 or pno == end:
            rate = done / max(time.time() - t0, 0.01)
            eta = (end - pno) / rate if rate else 0
            print(f'[{pno}/{end}] +{done} (skip {skipped}) last={el:.2f}s rate={rate:.2f}p/s eta={eta/60:.1f}min', flush=True)
    print(f'FINISHED done={done} skipped={skipped} total_elapsed={(time.time()-t0)/60:.1f}min', flush=True)


if __name__ == '__main__':
    main()
