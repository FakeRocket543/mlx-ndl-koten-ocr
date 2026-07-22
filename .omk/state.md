# Alimeniverse OCR — Project State

## Current Status (2026-07-23 00:05)

### Completed
- Japan NDL OCR: 126 books, 13,912 text files ✅
- France/Italy from Archive.org: 78 books ✅
- MLX ports: PARSeq (7.2x), TrOCR (8.4x) ✅
- VLM OCR (Qwen3.7-plus via OpenRouter): 7 木版書 ✅
  - tofu-hyakuchin-zokuhen-real: 42p VLM + 67p revised ✅
  - konnyaku-hyakuchin: 40p VLM + 42p revised ✅
  - kaku-keiran: 29p VLM + 45p revised ✅
  - tai-hyakuchin-real: 30p VLM + 22p revised ✅
  - kansho-hyakuchin: 16p VLM ✅
  - yowa-no-chazuke: 35p VLM ✅
  - waka-shokumotsu-honzou: 30p VLM done, pages 31-84 running now
- 臺灣料理之栞 OCR: 90 images, 2524 lines ✅
- 大根一式料理秘密箱 VLM re-OCR ✅
- 台糖研究所 5 冊 PDF → images → OCR (1971 done, others images only) ✅
- NDL scans exhausted (848977-849188, 960000-1400000, 2533000-2550000) ✅
- All /tmp outputs archived into repo ✅

### In Progress
- **NCL agriculture OCR** — ncl-nonglin (86p) + ncl-nursery (76p), PID 41693
  - Log: /private/tmp/vlm_ncl_all.log

### Just Completed
- **waka-shokumotsu-honzou VLM** all 84 pages ✅ + revised/ ✅
- **taisugar OCR** all 4 years done ✅
  - 1974: 18/20 pages (2 content-filtered)
  - 1979: 21/24 pages (3 content-filtered)
  - 1990: 27/28 pages
  - 1995: 28/32 pages (4 content-filtered)
  - Total: 94 pages OCR'd

### Next Tasks
1. **NCL agriculture** — running now
2. **ctext.org Chinese texts** — 食憲鴻秘, 調鼎集, 養小錄
3. **Korean OCR test** — find 시의전서/음식디미방 PDFs, test VLM OCR on Korean

### Repo Structure (updated)
```
alimeniverse-ocr/
├── pages/                    # .gitignored — page images
│   ├── <book-name>/          # NDL books (126 dirs)
│   ├── taiwan-ryori-no-shiori/ # 89 images from NCL
│   ├── taisugar-{1971..1995}/  # PDF→image (30+20+24+28+32)
│   ├── ncl-nonglin/          # 86 images
│   └── ncl-nursery/          # 76 images
├── text/                     # OCR outputs
│   ├── ndl-<book>/           # per-page .txt + .json (PARSeq)
│   ├── ndl-<book>-vlm/       # per-page .txt (Qwen VLM)
│   ├── ndl-<book>/revised/   # cross-checked final
│   ├── taiwan-ryori-no-shiori/ # full.txt + batch*.txt
│   └── taisugar-research/    # summary + 1971 OCR
├── source-pdfs/              # .gitignored — original PDFs (7 files)
├── .omk/                     # project state & logs
│   ├── state.md
│   ├── logs/                 # archived run logs (12 files)
│   ├── project-report.md
│   ├── ocr-quality-plan.md
│   └── parseq-mlx-notes.md
├── ocr_vlm_openrouter.py     # VLM transcription script
├── batch_ocr_vlm.py          # batch VLM runner
├── ocr_mlx_pipeline.py       # MLX PARSeq pipeline
├── parseq_mlx.py             # MLX PARSeq model
└── batch_ocr_*.py            # batch runners
```

### Key Stats
| Category | Count |
|----------|-------|
| NDL books (Japan) | 126 |
| Total text files | ~13,912 |
| VLM 木版書 | 7 books, ~324 pages |
| Taiwan (NCL) | 1 book, 90 pages |
| Taisugar research | 5 PDFs, 134 pages (images), 1 OCR'd |
| NCL agriculture | 2 books, 162 pages (images only) |

### MLX PARSeq Port — Results
| Mode | Time | Throughput | vs ONNX |
|------|------|-----------|---------|
| MLX non-AR (full) | 2.56ms | 390 img/s | **7.2x faster** |
| MLX AR (full) | 31.7ms | 31 img/s | 1.7x slower |
| ONNX CPU | 18.55ms | 54 img/s | baseline |
