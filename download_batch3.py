#!/usr/bin/env python3
"""Batch 3: Additional home cooking, kappou, and specialty books."""

import sys
sys.path.insert(0, '.')
from download_ndl import download_book
from pathlib import Path

BOOKS_BATCH3 = [
    # 家庭料理追加
    ("849004", "katei-ryoriho-wayo-secchu", "家庭料理法：和洋折衷", 105),
    ("849006", "katei-wayo-ryoriho", "家庭和洋料理法", 125),
    ("849007", "kamado-no-nigiwai", "竈の賑ひ：日用助食", 35),
    ("849034", "shiki-no-daidokoro", "四季の台所", 110),
    ("849040", "shiki-wayo-ryori-sokusei", "四季和洋料理法：簡易速成", 145),
    ("849042", "nyobo-no-kiten", "仕出しいらず女房の気転", 95),
    ("849048", "jitsuyou-katei-ryoriho", "実用家庭料理法", 60),
    ("849101", "daidokoro-komon", "台所顧問", 120),
    # 割烹・調理
    ("848988", "kajitsu-sosai-choriho", "果実蔬菜新調理法", 55),
    ("848993", "kappo-no-shiori", "割烹之栞：家庭実用", 65),
    ("849045", "jitsuyou-kappo-kogi", "実用割烹講義録", 80),
    ("849069", "seiyo-kasai-choriho", "西洋果菜調理法", 35),
    ("849106", "tsukemono-shiokagen", "漬物塩加減", 30),
    ("849125", "nihon-kaji-choriho", "日本家事調理法", 95),
    ("849013", "kudamono-kashi", "果物菓子手製法", 85),
    ("849014", "kuriya-no-kokoroe", "厨のこころえ", 80),
    ("849017", "butaniku-chozou-ryori", "軽便豚肉貯蔵及料理法", 40),
]

if __name__ == "__main__":
    output_dir = Path(__file__).parent / "pages"
    output_dir.mkdir(exist_ok=True)

    total = 0
    for pid, slug, desc, est_pages in BOOKS_BATCH3:
        n = download_book(pid, slug, desc, est_pages, output_dir)
        total += n

    print(f"\n{'='*60}")
    print(f"  Batch 3 Total: {total} pages across {len(BOOKS_BATCH3)} books")
    print(f"{'='*60}")
