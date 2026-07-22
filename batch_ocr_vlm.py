#!/usr/bin/env python3
"""Batch VLM OCR using Qwen3.5-9B via llama-mtmd-cli.

For pages where PARSeq-lite failed (tables, statistics, complex layouts).
"""
import subprocess, os, time, sys
from pathlib import Path

MODEL = "/Users/fl/projets/alimeniverse-ocr/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf"
MMPROJ = "/Users/fl/projets/alimeniverse-ocr/models/qwen3.5-9b/mmproj-F16.gguf"
CLI = "/opt/homebrew/bin/llama-mtmd-cli"
PROMPT = "/no_think\nOCR。原文通り出力。"

def ocr_page(image_path: str) -> str:
    """OCR a single page using Qwen3.5-9B VLM."""
    result = subprocess.run(
        [CLI, "-m", MODEL, "--mmproj", MMPROJ,
         "--image", image_path,
         "-p", PROMPT,
         "-n", "1024", "--temp", "0", "--repeat-penalty", "1.3", "-ngl", "99"],
        capture_output=True, text=True, timeout=60
    )
    output = result.stdout
    # Remove <think></think> tags
    if "<think>" in output:
        output = output.split("</think>")[-1]
    return output.strip()

def main():
    # Books to re-OCR with VLM (ones with poor PARSeq results)
    books = [
        "tougyou-binran-v1",        # 糖業便覧 (769p) - tables/stats
        "yokohama-shokin-satou",     # 横浜正金銀行 (210p) - tables
        "naichi-satou-yunyu",        # 内地砂糖輸出入高表 (49p) - pure tables
        "java-kansha-kouhai",        # 爪哇甘蔗交配 (50p) - tables
    ]
    
    base_dir = Path("/Users/fl/projets/alimeniverse-ocr")
    total_pages = 0
    t_start = time.time()
    
    for book in books:
        pages_dir = base_dir / "pages" / book
        out_dir = base_dir / "text" / f"ndl-{book}-vlm"
        out_dir.mkdir(parents=True, exist_ok=True)
        
        images = sorted(pages_dir.glob("*.jpg"))
        if not images:
            continue
        
        print(f"\n{'='*60}", flush=True)
        print(f"  {book} ({len(images)} pages) → {out_dir.name}", flush=True)
        print(f"{'='*60}", flush=True)
        
        for i, img in enumerate(images):
            t0 = time.time()
            try:
                text = ocr_page(str(img))
            except subprocess.TimeoutExpired:
                text = "[TIMEOUT]"
            except Exception as e:
                text = f"[ERROR: {e}]"
            
            elapsed = time.time() - t0
            
            # Save
            with open(out_dir / f"{img.stem}.txt", "w", encoding="utf-8") as f:
                f.write(text)
            
            total_pages += 1
            
            if (i + 1) % 10 == 0 or i == 0:
                total_elapsed = time.time() - t_start
                rate = total_pages / total_elapsed
                remaining = sum(len(list((base_dir / "pages" / b).glob("*.jpg"))) for b in books) - total_pages
                eta = remaining / rate if rate > 0 else 0
                print(f"  [{i+1}/{len(images)}] {img.stem} ({elapsed:.1f}s) | Total: {total_pages} ETA: {eta/60:.0f}min", flush=True)
    
    total_time = time.time() - t_start
    print(f"\n=== Done: {total_pages} pages in {total_time/60:.1f}min ({total_pages/total_time*60:.0f} pages/min) ===", flush=True)

if __name__ == "__main__":
    main()
