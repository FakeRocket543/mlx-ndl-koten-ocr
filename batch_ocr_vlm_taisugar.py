#!/usr/bin/env python3
"""VLM OCR for taisugar research PDFs (Chinese printed text).

Images use p-XX.jpg naming convention.
"""
import os
import sys
import time
import base64
import httpx
from pathlib import Path

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL = "qwen/qwen3.7-plus"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """你是台灣糖業文獻 OCR 專家。請將圖片中的中文文字完整轉錄。

規則：
- 保留原文排版結構（標題、段落、表格）
- 表格用 markdown 格式呈現
- 數字、年份保持原樣
- 英文人名/學名保持原文
- 無法辨識的字用□標示
- 圖片或照片標註為 [圖]"""

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def transcribe_page(image_path: str) -> str:
    img_b64 = encode_image(image_path)
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": "請轉錄這頁文字。"},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{img_b64}"
                }}
            ]}
        ],
        "max_tokens": 4096,
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    for attempt in range(3):
        try:
            resp = httpx.post(ENDPOINT, json=payload, headers=headers, timeout=120)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            elif resp.status_code == 429:
                time.sleep(10 * (attempt + 1))
            else:
                print(f"    Error {resp.status_code}: {resp.text[:200]}", flush=True)
                time.sleep(5)
        except Exception as e:
            print(f"    Exception: {e}", flush=True)
            time.sleep(5)
    return ""

def main():
    if not API_KEY:
        print("Error: OPENROUTER_API_KEY not set")
        sys.exit(1)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", required=True, help="Directory name in pages/")
    args = parser.parse_args()

    pages_dir = Path("pages") / args.book
    output_dir = Path("text") / args.book
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(pages_dir.glob("p-*.jpg"))
    print(f"Transcribing {len(images)} pages from {args.book} via {MODEL}")

    for i, img_path in enumerate(images):
        stem = img_path.stem
        out_file = output_dir / f"{stem}.txt"
        if out_file.exists():
            continue
        t0 = time.time()
        text = transcribe_page(str(img_path))
        elapsed = time.time() - t0
        if text:
            out_file.write_text(text, encoding="utf-8")
            lines = len(text.split("\n"))
            print(f"  [{i+1}/{len(images)}] {stem} ({elapsed:.1f}s, {lines} lines)", flush=True)
        else:
            print(f"  [{i+1}/{len(images)}] {stem} FAILED", flush=True)
        time.sleep(1)
    print("Done!")

if __name__ == "__main__":
    main()
