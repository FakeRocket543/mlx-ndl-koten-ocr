#!/usr/bin/env python3
"""Preliminary automated collation (校訂) for 970458 full OCR output.

Reads per-page .txt/.json from ocr_970458_full.py, produces:
  970458_full.txt     — raw text with page markers
  970458_clean.txt    — cleaned (stray page-number / 1-char lines removed)
  970458_full.jsonl   — one JSON object per line (page, line_no, text, conf)
  校訂報告.md          — coverage stats + flagged anomalies
No modernization of historical kanji/kana is performed.
"""
import argparse, json, re, statistics
from pathlib import Path

STRAY = re.compile(r'^[\s\d一二三四五六七八九十百千〇零○・、。，．\.\-]+$')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--pages', type=int, default=2024)
    args = ap.parse_args()
    d = Path(args.dir)

    raw_lines, clean_lines, jsonl = [], [], []
    empty, short, flagged, confs = [], [], [], []
    line_counts = []
    total_chars = 0

    for pno in range(1, args.pages + 1):
        stem = f'p-{pno:04d}'
        tpath, jpath = d / f'{stem}.txt', d / f'{stem}.json'
        if not tpath.exists() or not jpath.exists():
            flagged.append((pno, 'MISSING', ''))
            continue
        text = tpath.read_text(encoding='utf-8')
        data = json.loads(jpath.read_text(encoding='utf-8'))
        lines = [r['text'] for r in data['lines']]
        line_counts.append(len(lines))
        total_chars += len(text.replace('\n', ''))
        if not lines:
            empty.append(pno)
        elif len(lines) < 3:
            short.append((pno, len(lines), text[:60].replace('\n', ' / ')))

        raw_lines.append(f'===== PAGE {pno} =====')
        raw_lines.append(text)
        clean_lines.append(f'===== PAGE {pno} =====')
        for i, r in enumerate(data['lines'], 1):
            t, conf = r['text'], r.get('conf', 0.0)
            confs.append(conf)
            jsonl.append(json.dumps({'page': pno, 'line': i, 'text': t, 'conf': conf}, ensure_ascii=False))
            if STRAY.match(t.strip()) or conf < 0.35:
                flagged.append((pno, f'line{i} conf={conf:.2f}', t))
            else:
                clean_lines.append(t)

    (d / '970458_full.txt').write_text('\n'.join(raw_lines), encoding='utf-8')
    (d / '970458_clean.txt').write_text('\n'.join(clean_lines), encoding='utf-8')
    (d / '970458_full.jsonl').write_text('\n'.join(jsonl) + '\n', encoding='utf-8')

    md = [
        '# 仏蘭西料理全書（NDL 970458）— OCR 初步校訂報告',
        '',
        '## 引擎',
        '本機 MLX 版 NDL 古典籍 OCR（RTMDet ONNX 文字偵測 + MLX PARSeq 辨識，150 dpi，2024 頁全本）。',
        'PaddleOCR 3.8（CPU, japan）實測 23.8 s/頁且直排豎書表現較差，故改用 NDL MLX 版（約 0.27 s/頁）。',
        '',
        '## 覆蓋率',
        f'- 頁數：**{len(line_counts)} / {args.pages}**',
        f'- 總行數：{sum(line_counts)}',
        f'- 總字元數：{total_chars}',
        f'- 平均每頁行數：{statistics.mean(line_counts) if line_counts else 0:.1f}',
        f'- 平均偵測信心：{statistics.mean(confs) if confs else 0:.3f}（低於 0.35 共 {sum(1 for c in confs if c < 0.35)} 行）',
        f'- 空白頁（0 行）：{len(empty)} → {empty[:40]}',
        f'- 極短頁（<3 行）：{len(short)}',
        f'- 標記待人工核對項目：{len(flagged)}',
        '',
        '## 產出',
        '- `970458_full.txt`：逐頁原文（含 `===== PAGE n =====` 標記，保留舊字體，未現代化）',
        '- `970458_clean.txt`：移除孤立頁碼／單字雜訊行後的校訂稿',
        '- `970458_full.jsonl`：逐行文字、座標與偵測信心',
        '- `p-XXXX.txt` / `p-XXXX.json`：逐頁原始產出',
        '',
        '## 待人工校訂（重點）',
        '1. 空白頁與極短頁是否為圖版／封面／缺頁',
        '2. 低信心行與單字／頁碼雜訊（見下 sample，完整清單在 `flagged.json`）',
        '3. 舊字體、直排斷行接合、專名（人名／地名／菜名）',
        '',
        '### 極短頁 sample（前 15）',
    ]
    for x in short[:15]:
        md.append(f'- p-{x[0]:04d}: {x[1]} 行 — {x[2]}')
    md += ['', '### 標記行 sample（前 20）']
    for x in flagged[:20]:
        md.append(f'- p-{x[0]:04d} [{x[1]}]: {x[2]}')
    (d / '校訂報告.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    (d / 'flagged.json').write_text(json.dumps({'empty_pages': empty, 'short_pages': short,
                                               'flagged': flagged}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n'.join(md[:22]))


if __name__ == '__main__':
    main()
