#!/usr/bin/env python3
"""NDL batch 2 — 角鶏卵 + 鯛百珍 + 洋食 + 古籍"""
import json, os, sys, time, urllib.request

BOOKS = [
    # 百珍系列追加
    ("10-角鶏卵", 2534171, 43),
    ("14-鯛百珍", 2536202, 39),
    ("15-各地特殊料理百珍", 849173, 90),
    # 江戶古籍
    ("16-巻懐食鏡", 2536954, 213),
    ("17-素人庖丁_上", 849059, 46),
    ("18-素人庖丁_下", 849060, 27),
    ("19-四季漬物塩嘉言", 849033, 24),
    ("20-万宝珍書_食料之部", 849135, 40),
    # 洋食・異國料理
    ("21-西洋料理指南_上", 849073, 33),
    ("22-西洋料理指南_下", 849074, 46),
    ("23-欧米魚介新料理", 848981, 185),
    ("24-日本西洋支那三風料理", 849032, 49),
    ("25-実用家庭支那料理法", 849046, 118),
    ("26-軽便西洋料理法指南", 849016, 39),
    ("27-西洋料理法大全", 849086, 502),
    ("28-和洋卵料理法", 849187, 113),
    # 其他有趣古籍
    ("29-食鏡", 849055, 14),
    ("30-事物見立料理", 849052, 134),
    ("31-厨のこころえ", 849014, 75),
    ("32-料理秘伝法_珍客即席", 849165, 42),
    ("33-通俗すっぽん料理", 849103, 22),
    ("34-草木谷庵の手なべ_前", 849095, 97),
    ("35-草木谷庵の手なべ_後", 849096, 58),
]

BASE = os.path.dirname(os.path.abspath(__file__))

def download_book(dirname, pid, total_pages):
    outdir = os.path.join(BASE, dirname)
    os.makedirs(outdir, exist_ok=True)
    for page in range(1, total_pages + 1):
        outfile = os.path.join(outdir, f"{page:03d}.jpg")
        if os.path.exists(outfile):
            continue
        url = f"https://dl.ndl.go.jp/api/iiif/{pid}/R{page:07d}/full/full/0/default.jpg"
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, outfile)
                size = os.path.getsize(outfile) // 1024
                print(f"  [{page}/{total_pages}] {size}KB", flush=True)
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
                else:
                    print(f"  [{page}/{total_pages}] FAILED: {e}", flush=True)
        time.sleep(2)  # 2秒間隔避 rate limit

def main():
    start_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for i, (dirname, pid, pages) in enumerate(BOOKS):
        if i < start_idx:
            continue
        print(f"\n=== {dirname} (pid/{pid}, {pages}p) ===", flush=True)
        download_book(dirname, pid, pages)
        print(f"  Done!", flush=True)

if __name__ == "__main__":
    main()
