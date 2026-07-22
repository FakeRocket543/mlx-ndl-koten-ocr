#!/usr/bin/env python3
"""Batch 4: All remaining food books from 848900-849200 not already queued."""

import sys
sys.path.insert(0, '.')
from download_ndl import download_book
from pathlib import Path

BOOKS_BATCH4 = [
    # 壽司！！
    ("848995", "katei-sushi-no-tsukekata", "家庭鮓のつけかた", 110),
    # 菓子追加
    ("848996", "katei-seika-no-shiori", "家庭製菓之栞", 125),
    # 料理教本/料理法
    ("849050", "jitsuyou-ryori-kyohon", "実用料理教本", 145),
    ("849051", "jitsuyou-ryoriho", "実用料理法", 165),
    ("849052", "jibutsu-mitate-ryori", "事物見立料理", 140),
    ("849053", "shufu-no-tomo", "主婦之友", 140),
    ("849058", "shokumotsu-ryori-kenkyu", "食物及料理の研究", 145),
    # 素人庖丁（刺身・切り方）
    ("849059", "shiroto-hocho-jo", "素人庖丁：即席料理 上", 50),
    ("849060", "shiroto-hocho-ge", "素人庖丁：即席料理 下", 30),
    ("849063", "shiroto-ryori-sousai", "素人料理年中惣菜の仕方", 150),
    # 料理談/教科書
    ("849067", "shinpen-ryoridan", "新編料理談", 140),
    ("849071", "seiyo-ryori-kyokasho", "西洋料理教科書", 210),
    ("849072", "seiyo-ryori-kuriya-no-tomo", "西洋料理厨の友", 115),
    # 手なべ（鍋料理）
    ("849095", "kusakidanian-tenabe-zen", "草木谷庵の手なべ 前編", 100),
    ("849096", "kusakidanian-tenabe-go", "草木谷庵の手なべ 後編", 60),
    # 惣菜追加
    ("849142", "mainichi-osouzai", "毎日のお惣菜", 60),
    # 野菜料理
    ("849144", "yasai-ryori", "野菜料理", 135),
    ("849145", "yasai-ryori-kensho", "野菜料理：報知新聞懸賞当選", 85),
    # 料理節用
    ("849156", "ryori-setsuyo-kateireki", "料理節用家庭暦", 115),
    # 和洋追加
    ("849179", "wayo-katei-ryoriho", "和洋家庭料理法", 150),
    ("849186", "wayo-shiroto-ryori-shiki", "和洋素人料理法：四季包丁", 165),
    ("849188", "wayo-ryori", "和洋料理", 135),
    # 料理独案内（6巻セット）
    ("849166", "ryori-hitoriannnai-1", "日本支那西洋料理独案内 1", 80),
    ("849167", "ryori-hitoriannnai-2", "日本支那西洋料理独案内 2", 75),
    ("849168", "ryori-hitoriannnai-3", "日本支那西洋料理独案内 3", 75),
    ("849169", "ryori-hitoriannnai-4", "日本支那西洋料理独案内 4", 65),
    ("849170", "ryori-hitoriannnai-5", "日本支那西洋料理独案内 5", 60),
    ("849171", "ryori-hitoriannnai-6", "日本支那西洋料理独案内 6", 50),
    # その他
    ("849010", "kan-i-ryori", "簡易料理", 75),
    ("849016", "keiben-seiyo-ryori", "軽便西洋料理法指南", 45),
    ("849041", "shushoku-kome-suisan", "主食米炊爨調理新法", 30),
    ("849081", "seiyo-ryoriho-2", "西洋料理法", 100),
    ("849085", "seiyo-ryoriho-sokusei", "西洋料理方：即席簡便", 60),
    ("849087", "seiyo-ryoriho-kondate", "西洋料理法と献立", 95),
    ("849089", "sokuseki-ryoriho", "即席料理法：仕出しいらず", 35),
    ("849110", "tegaru-seiyo-ryori", "手軽西洋料理法", 40),
    ("849135", "manpo-chinsho-shokuryo", "万宝珍書 食料之部", 45),
    ("849138", "fuji-chinkyaku-hocho", "不時珍客即席庖丁", 30),
    ("849160", "ryori-to-saho", "料理と作法", 50),
    ("849164", "ryori-hikki", "料理筆記", 65),
    ("849165", "ryori-hidenho", "料理秘伝法：珍客即席", 45),
    ("848984", "kyakurai-kondate", "客来献立御膳の仕方", 30),
    ("849148", "yoshoku-okeiko", "洋食のおけいこ：来客御馳走", 35),
    ("849153", "ryori-koshuhikki", "料理講習筆記", 45),
    # 衛生/食養
    ("848987", "kagakuteki-shokuyo", "化学的食養の調和", 80),
    ("849119", "nichiyou-shokumotsu-yojin", "日用食物の用心", 25),
    ("935629", "kusuri-shokumotsu", "薬になる食物と病人の食物", 160),
]

if __name__ == "__main__":
    output_dir = Path(__file__).parent / "pages"
    output_dir.mkdir(exist_ok=True)

    total = 0
    for pid, slug, desc, est_pages in BOOKS_BATCH4:
        n = download_book(pid, slug, desc, est_pages, output_dir)
        total += n

    print(f"\n{'='*60}")
    print(f"  Batch 4 Total: {total} pages across {len(BOOKS_BATCH4)} books")
    print(f"{'='*60}")
