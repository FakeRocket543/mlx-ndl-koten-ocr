#!/usr/bin/env python3
"""OCR Meiji-era printed books using Qwen2.5-VL via mlx-vlm."""

import os
import sys
import json
from pathlib import Path
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_ID = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
PROMPT = "この画像の日本語テキストを正確に書き起こしてください。レイアウトは無視して、テキストの内容だけを出力してください。"

def ocr_pages(input_dir: Path, output_file: Path, model=None, processor=None):
    """OCR all JPEG pages in input_dir, write combined text to output_file."""
    pages = sorted(input_dir.glob("*.jpg"))
    if not pages:
        print(f"No .jpg files found in {input_dir}")
        return

    print(f"Processing {len(pages)} pages from {input_dir}")
    results = []

    for i, page_path in enumerate(pages):
        # Skip very small files (likely blank pages)
        if page_path.stat().st_size < 10000:
            print(f"  [{i+1}/{len(pages)}] {page_path.name} — skipped (likely blank)")
            results.append(f"\n--- Page {i+1} (blank) ---\n")
            continue

        print(f"  [{i+1}/{len(pages)}] {page_path.name}...", end=" ", flush=True)

        try:
            output = generate(
                model,
                processor,
                str(page_path),
                PROMPT,
                max_tokens=2048,
                temperature=0.1,
                verbose=False,
            )
            text = output.strip() if isinstance(output, str) else str(output)
            results.append(f"\n--- Page {i+1} ---\n{text}\n")
            print(f"OK ({len(text)} chars)")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append(f"\n--- Page {i+1} (error: {e}) ---\n")

    # Write combined output
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(results))
    print(f"\nDone! Output: {output_file} ({output_file.stat().st_size} bytes)")


def main():
    base = Path(__file__).parent

    print(f"Loading model: {MODEL_ID}")
    model, processor = load(MODEL_ID)
    print("Model loaded.\n")

    # Define OCR jobs
    jobs = [
        (base / "pages/seiyo-ryori-shinan/vol1", base / "text/seiyo-ryori-shinan-vol1.txt"),
        (base / "pages/seiyo-ryori-shinan/vol2", base / "text/seiyo-ryori-shinan-vol2.txt"),
    ]

    # Allow selecting specific job via CLI arg
    if len(sys.argv) > 1:
        idx = int(sys.argv[1])
        jobs = [jobs[idx]]

    for input_dir, output_file in jobs:
        if not input_dir.exists():
            print(f"Skipping {input_dir} (not found)")
            continue
        if output_file.exists():
            print(f"Skipping {output_file} (already exists)")
            continue
        ocr_pages(input_dir, output_file, model, processor)


if __name__ == "__main__":
    main()
