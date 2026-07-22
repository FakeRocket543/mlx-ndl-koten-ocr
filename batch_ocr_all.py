#!/usr/bin/env python3
"""Batch OCR all downloaded NDL pages using ndlkotenocr-lite.

Processes each book directory in pages/ and outputs text to text/ndl-{bookname}/
Skips books that have already been OCR'd.
"""
import os
import sys
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PAGES_DIR = BASE_DIR / "pages"
TEXT_DIR = BASE_DIR / "text"
OCR_SCRIPT = BASE_DIR / "ndlkotenocr-lite/src/ocr.py"
OCR_SRC = BASE_DIR / "ndlkotenocr-lite/src"

def count_pages(book_dir):
    """Count .jpg files in a book directory."""
    return len(list(book_dir.glob("*.jpg")))

def is_ocrd(book_name):
    """Check if book already has OCR output."""
    out_dir = TEXT_DIR / f"ndl-{book_name}"
    if not out_dir.exists():
        return False
    # Check if there's at least one txt/xml file
    txt_files = list(out_dir.glob("*.txt")) + list(out_dir.glob("*.xml"))
    return len(txt_files) > 0

def ocr_book(book_dir):
    """Run NDL OCR on a single book directory."""
    book_name = book_dir.name
    out_dir = TEXT_DIR / f"ndl-{book_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    n_pages = count_pages(book_dir)
    print(f"  OCR: {book_name} ({n_pages} pages) → {out_dir}")
    
    cmd = [
        sys.executable, str(OCR_SCRIPT),
        "--sourcedir", str(book_dir.resolve()),
        "--output", str(out_dir.resolve()),
        "--device", "cpu",
    ]
    
    t0 = time.time()
    result = subprocess.run(
        cmd, capture_output=True, text=True, 
        cwd=str(OCR_SRC),
    )
    elapsed = time.time() - t0
    
    if result.returncode != 0:
        print(f"  ❌ FAILED ({elapsed:.1f}s)")
        print(f"     stderr: {result.stderr[:200]}")
        return False
    
    print(f"  ✅ Done ({elapsed:.1f}s, {n_pages/elapsed:.1f} pages/s)")
    return True

def main():
    if not PAGES_DIR.exists():
        print(f"Error: {PAGES_DIR} not found")
        return
    
    TEXT_DIR.mkdir(exist_ok=True)
    
    # Get all book directories
    books = sorted([d for d in PAGES_DIR.iterdir() if d.is_dir()])
    
    # Stats
    total_pages = sum(count_pages(b) for b in books)
    already_done = [b for b in books if is_ocrd(b.name)]
    todo = [b for b in books if not is_ocrd(b.name)]
    
    print(f"=== NDL Batch OCR ===")
    print(f"Total: {len(books)} books, {total_pages} pages")
    print(f"Done:  {len(already_done)} books")
    print(f"Todo:  {len(todo)} books")
    print()
    
    if not todo:
        print("All books already OCR'd!")
        return
    
    success = 0
    failed = 0
    t_start = time.time()
    
    for i, book_dir in enumerate(todo):
        print(f"[{i+1}/{len(todo)}] ", end="")
        if ocr_book(book_dir):
            success += 1
        else:
            failed += 1
    
    total_time = time.time() - t_start
    print(f"\n=== Summary ===")
    print(f"Success: {success}, Failed: {failed}")
    print(f"Total time: {total_time/60:.1f} min")

if __name__ == "__main__":
    main()
