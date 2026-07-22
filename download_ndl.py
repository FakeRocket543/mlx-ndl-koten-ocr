#!/usr/bin/env python3
"""Download page images from NDL Digital Collections via IIIF API."""

import os
import sys
import time
import urllib.request
from pathlib import Path


# NDL IIIF image URL pattern
# https://dl.ndl.go.jp/api/iiif/{pid}/p{page}/full/max/0/default.jpg
IIIF_URL = "https://dl.ndl.go.jp/api/iiif/{pid}/p{page}/full/1024,/0/default.jpg"

# Books to download
BOOKS = [
    # === 已下載/進行中 (batch 1) ===
    # ("2536494", "tofu-hyakuchin-seihan", "豆腐百珍 正編 (1782)", 50),  # already have
    # === 魚介 ===
    ("848981", "oubei-gyokai-shin-ryori", "欧米魚介新料理", 190),
    ("849088", "senbi-hen", "鮮美篇：家事経済", 30),
    ("849103", "suppon-ryori", "通俗すっぽん料理", 25),
    ("849141", "hokkaido-gyosai-ryori", "北海道魚菜応用家庭和洋料理", 155),
    # === 大部頭 ===
    ("849086", "seiyo-ryoriho-taizen", "西洋料理法大全", 510),
    ("849126", "nihon-shokushi", "日本食志：日本食品滋養及沿革説", 285),
    ("849157", "ryori-taikan", "料理大観", 220),
    ("849158", "ryori-tebiki", "料理手ひき：日用家庭", 220),
    ("849159", "ryori-tebikigusa", "料理手引草", 180),
    # === 和洋中 ===
    ("849175", "wasei-seiyo-ryoriho", "和清西洋料理法自在", 165),
    ("849185", "wayo-shiroto-ryori", "和洋素人料理：家庭重宝", 170),
    ("849187", "wayo-tamago-ryoriho", "和洋卵料理法", 120),
    ("849046", "jitsuyou-shina-ryori", "実用家庭支那料理法", 125),
    ("849032", "sanpu-ryori", "日本・西那・西洋三風料理滋味之饗奏", 55),
    # === 家庭料理 ===
    ("849001", "katei-ryori-tsu", "家庭料理通", 155),
    ("849003", "katei-ryoriho", "家庭料理法", 165),
    ("849005", "katei-ryoriho-wayo", "家庭料理法：和洋実用", 140),
    ("849039", "shiki-ryori", "四季料理", 180),
    ("849028", "saishin-wayo-ryori", "最新和洋料理法：附・家庭菓子の製法", 130),
    ("849094", "souzai-ryori", "惣菜料理のおけいこ", 110),
    # === 専門 ===
    ("849015", "guntai-ryoriho", "軍隊料理法", 95),
    ("849173", "kakuchi-tokusu-hyakuchin", "各地特殊料理百珍", 95),
    ("849084", "seiyo-ryoriho-katei", "西洋料理法：家庭の友", 270),
    ("848977", "kansho-hyakuchin", "甘藷百珍：手軽料理", 20),
    ("848978", "eisei-shokumotsu", "衛生食物調理法", 90),
    ("849130", "nenchu-sousai", "年中総菜料理", 160),
    ("849033", "shiki-tsukemono", "四季漬物塩嘉言", 30),
    ("849129", "nihon-ryoriho", "日本料理法", 205),
    ("849147", "yoshoku-to-kashi", "洋食と菓子のこしらへかた", 115),
]


def download_book(pid, slug, description, max_pages, output_dir):
    """Download all pages of a book."""
    book_dir = output_dir / slug
    book_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"  PID: {pid} → {book_dir}")
    print(f"{'='*60}")

    # Try downloading pages until we get a 404
    page = 1
    consecutive_errors = 0
    downloaded = 0

    while page <= max_pages + 20:  # allow some overshoot
        out_file = book_dir / f"page_{page:03d}.jpg"

        if out_file.exists() and out_file.stat().st_size > 5000:
            page += 1
            downloaded += 1
            continue

        url = IIIF_URL.format(pid=pid, page=page)

        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) alimeniverse-ocr/1.0'
            })
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()

            if len(data) < 1000:
                # Likely an error page or blank
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    print(f"  Stopping at page {page} (3 consecutive small responses)")
                    break
            else:
                with open(out_file, 'wb') as f:
                    f.write(data)
                downloaded += 1
                consecutive_errors = 0

                if page % 10 == 0 or page <= 3:
                    print(f"  [{page}] {len(data):,} bytes")

        except urllib.error.HTTPError as e:
            if e.code == 404:
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    print(f"  Stopping at page {page} (404)")
                    break
            else:
                print(f"  [{page}] HTTP {e.code}")
                consecutive_errors += 1
        except Exception as e:
            print(f"  [{page}] Error: {e}")
            consecutive_errors += 1

        # Be polite to NDL
        time.sleep(0.5)
        page += 1

    print(f"  Done: {downloaded} pages downloaded")
    return downloaded


def main():
    output_dir = Path(__file__).parent / "pages"
    output_dir.mkdir(exist_ok=True)

    # Allow selecting specific book by index
    books = BOOKS
    if len(sys.argv) > 1:
        indices = [int(i) for i in sys.argv[1:]]
        books = [BOOKS[i] for i in indices]

    total = 0
    for pid, slug, desc, est_pages in books:
        n = download_book(pid, slug, desc, est_pages, output_dir)
        total += n

    print(f"\n{'='*60}")
    print(f"  Total: {total} pages across {len(books)} books")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
