#!/usr/bin/env python3
"""Batch OCR all books using MLX pipeline (RTMDet ONNX + MLX PARSeq).

Keeps models loaded in memory - much faster than subprocess approach.
"""
import sys
sys.path.insert(0, 'ndlkotenocr-lite/src')

import time
from pathlib import Path
from ocr_mlx_pipeline import MLXPARSeqRecognizer, process_page
from rtmdet import RTMDet
from yaml import safe_load

BASE = Path(__file__).resolve().parent
PAGES_DIR = BASE / "pages"
TEXT_DIR = BASE / "text"

def is_done(book_name):
    out_dir = TEXT_DIR / f"ndl-{book_name}"
    if not out_dir.exists():
        return False
    return len(list(out_dir.glob("*.txt"))) > 0

def main():
    # Init models once
    src = BASE / 'ndlkotenocr-lite' / 'src'
    
    print("Loading RTMDet...")
    detector = RTMDet(
        model_path=str(src / 'model' / 'rtmdet-s-1280x1280.onnx'),
        class_mapping_path=str(src / 'config' / 'ndl.yaml'),
        score_threshold=0.3, conf_thresold=0.3, iou_threshold=0.3, device='cpu',
    )
    
    print("Loading MLX PARSeq...")
    with open(str(src / 'config' / 'NDLmoji.yaml'), encoding='utf-8') as f:
        charlist = list(safe_load(f)['model']['charset_train'])
    recognizer = MLXPARSeqRecognizer(
        weights_path=str(src / 'model' / 'parseq-mlx-weights.npz'),
        charlist=charlist, batch_size=20,
    )
    print("Models loaded.\n")
    
    # Get books
    books = sorted([d for d in PAGES_DIR.iterdir() if d.is_dir()])
    todo = [b for b in books if not is_done(b.name)]
    
    total_pages = sum(len(list(b.glob("*.jpg"))) for b in todo)
    print(f"=== MLX Batch OCR ===")
    print(f"Todo: {len(todo)} books, ~{total_pages} pages")
    print(f"Estimated: {total_pages * 1.0:.0f}s = {total_pages/60:.0f} min\n")
    
    import json
    pages_done = 0
    t_global = time.time()
    
    for bi, book_dir in enumerate(todo):
        out_dir = TEXT_DIR / f"ndl-{book_dir.name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        
        images = sorted(book_dir.glob("*.jpg"))
        if not images:
            continue
        
        t_book = time.time()
        for img_path in images:
            text, results = process_page(detector, recognizer, str(img_path))
            stem = img_path.stem
            with open(out_dir / f"{stem}.txt", 'w', encoding='utf-8') as f:
                f.write(text)
            with open(out_dir / f"{stem}.json", 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False)
            pages_done += 1
        
        elapsed_book = time.time() - t_book
        rate = len(images) / elapsed_book if elapsed_book > 0 else 0
        elapsed_total = time.time() - t_global
        overall_rate = pages_done / elapsed_total
        eta = (total_pages - pages_done) / overall_rate if overall_rate > 0 else 0
        
        print(f"[{bi+1}/{len(todo)}] {book_dir.name} ({len(images)}p, {elapsed_book:.0f}s, {rate:.1f}p/s) | Total: {pages_done}/{total_pages} ETA: {eta/60:.0f}min")
    
    total_time = time.time() - t_global
    print(f"\n=== Done: {pages_done} pages in {total_time/60:.1f}min ({pages_done/total_time:.1f} p/s) ===")

if __name__ == "__main__":
    main()
