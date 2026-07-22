#!/usr/bin/env python3
"""VLM-based kuzushiji transcription using OpenRouter (qwen3.7-plus).

Sends page images to VLM for full-page transcription, producing a second
opinion to cross-check against PARSeq MLX results.
"""
import os
import sys
import json
import time
import base64
import httpx
from pathlib import Path

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL = "qwen/qwen3.7-plus"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """あなたは江戸時代の古典籍（くずし字）を翻刻する専門家です。
画像に写っている日本語の古文書を、正確に現代の文字に翻刻してください。翻刻のみ出力し、解説や注釈は不要です。

ルール：
- 縦書きを右から左へ、上から下へ読む
- 変体仮名はひらがなに直す
- 踊り字（〻、〳〵、ゝ）はそのまま残す
- 読めない文字は□で示す
- 挿絵や装飾は [挿絵] と記す
- 料理名や項番号は改行で区切る
- 振り仮名があれば（ルビ）で示す"""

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
                {"type": "text", "text": "この画像を翻刻してください。"},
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
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            elif resp.status_code == 429:
                wait = 10 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s...", flush=True)
                time.sleep(wait)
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
    parser.add_argument("--book", required=True, help="Book directory name in pages/")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=999)
    args = parser.parse_args()
    
    pages_dir = Path("pages") / args.book
    output_dir = Path("text") / f"ndl-{args.book}-vlm"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    images = sorted(pages_dir.glob("*.jpg"))
    images = [img for img in images 
              if args.start <= int(img.stem.split("_")[1]) <= args.end]
    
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
        
        time.sleep(1)  # courtesy delay
    
    print("Done!")

if __name__ == "__main__":
    main()
