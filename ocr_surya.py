#!/usr/bin/env python3
"""OCR Meiji-era printed books using Surya OCR."""

import re
import sys
from pathlib import Path
from PIL import Image
from surya.recognition import RecognitionPredictor


def extract_text_from_page(rec_predictor, image_path: Path) -> str:
    """OCR a single page image and return cleaned text."""
    if image_path.stat().st_size < 10000:
        return ""  # Skip blank pages

    img = Image.open(image_path)
    results = rec_predictor([img], full_page=True)
    page = results[0]

    lines = []
    for block in page.blocks:
        if block.html and block.label in ("Text", "PageHeader", "PageFooter", "Caption"):
            # Strip HTML tags, normalize whitespace
            clean = re.sub(r"<br\s*/?>", "\n", block.html)
            clean = re.sub(r"<[^>]+>", "", clean)
            clean = clean.strip()
            if clean:
                lines.append(clean)

    return "\n".join(lines)


def ocr_book(input_dir: Path, output_file: Path, rec_predictor):
    """OCR all pages in a directory and write combined text."""
    pages = sorted(input_dir.glob("*.jpg"))
    if not pages:
        print(f"No pages found in {input_dir}")
        return

    print(f"Processing {len(pages)} pages from {input_dir}")
    all_text = []

    for i, page_path in enumerate(pages):
        print(f"  [{i+1}/{len(pages)}] {page_path.name}", end=" ", flush=True)
        text = extract_text_from_page(rec_predictor, page_path)
        if text:
            all_text.append(f"[p.{i+1}]\n{text}")
            print(f"({len(text)} chars)")
        else:
            print("(blank)")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n\n".join(all_text))

    print(f"\nDone: {output_file} ({output_file.stat().st_size:,} bytes)")


def main():
    base = Path(__file__).parent

    print("Loading Surya OCR model...")
    rec_predictor = RecognitionPredictor()
    print("Model loaded.\n")

    jobs = [
        (base / "pages/seiyo-ryori-shinan/vol1", base / "text/seiyo-ryori-shinan-vol1.txt"),
        (base / "pages/seiyo-ryori-shinan/vol2", base / "text/seiyo-ryori-shinan-vol2.txt"),
        (base / "pages/tofu-hyakuchin", base / "text/tofu-hyakuchin.txt"),
    ]

    # Allow selecting specific job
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
        ocr_book(input_dir, output_file, rec_predictor)


if __name__ == "__main__":
    main()
