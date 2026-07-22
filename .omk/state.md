# Alimeniverse OCR — Project State

## Current Status (2026-07-20 morning)

### Completed
- Japan OCR: 126 books, 13,912 text files, synced to p1 ✅
- France/Italy from Archive.org: 78 books, synced ✅
- MLX ports: PARSeq (7.2x), TrOCR (8.4x) ✅
- VLM OCR (Qwen3.5-9B): 1,078 pages + 2 fix passes ✅
- 6 new ANALYSIS-*.md on p1 ✅
- NDL scans exhausted (848977-849188, 960000-1400000, 2533000-2550000) ✅
- PID verification and correction ✅
- All processes stopped, GPU free ✅

### Next Tasks (from TASK-M4-READY.md)
1. **ctext.org Chinese texts** — 食憲鴻秘, 調鼎集, 養小錄
2. **Korean OCR test** — find 시의전서/음식디미방 PDFs, test VLM OCR on Korean
3. **Taiwan** — 臺灣料理之栞 not on NDL IIIF, need alternate source

### Key Files
- Local: /Users/fl/projets/alimeniverse-ocr/
- Remote: p1.lcn.tw:/home/felix/projets/alimeniverse/
- Qwen3.5-9B: models/qwen3.5-9b/ (Q4_K_M + mmproj)
- Reports: .omk/project-report.md, pg-mcp-plan.md, ocr-quality-plan.md

### MLX PARSeq Port — Results

| Mode | Time | Throughput | vs ONNX |
|------|------|-----------|---------|
| MLX non-AR (decode only) | 0.65ms | 1,545 img/s | — |
| MLX non-AR (full) | 2.56ms | 390 img/s | **7.2x faster** |
| MLX AR (full) | 31.7ms | 31 img/s | 1.7x slower |
| ONNX CPU | 18.55ms | 54 img/s | baseline |

**MLX non-AR is 7.2x faster than ONNX for PARSeq recognition alone.**
But the full OCR pipeline is bottlenecked by RTMDet detection (~87% of time).

### Accuracy Status
- MLX non-AR vs ONNX: **98/101 argmax match** at token level
- Text output differs because ONNX uses AR+10 refinement iters
- MLX AR without refinement: works (100/101 match with ONNX AR-only)
- Refinement not yet implemented (cloze mask bug)
- For batch OCR currently using the original ONNX pipeline (reliable)

### Architecture Understanding (Completed)
```
Q:  (N, 192) → reshape (N, 6, 32) → transpose [1,0,2] → (6, N, 32)
KV: (N, 384) → reshape (N, 2, 6, 32) → split → K:(6, 32, N), V:(6, N, 32)
Scale: sqrt(32) = 5.656854
Attention: (Q/scale) @ K^T → softmax → @ V
```
- 6 decoder heads, 32 head_dim ✅
- K/V split: K=first half, V=second half ✅
- Encoder verified exact match (<1e-4)

### Downloaded Books (104 total, 9,982 pages)
All from NDL PID range 848977-849188 (Meiji era food/recipe books, PDM)

### Completed OCR
- 西洋料理指南 vol1 (33p), vol2 (46p)
- 豆腐百珍 (15p)
- 家庭菓子製法 (164p)
- 豚肉貯蔵料理 (35p)
- 甘藷百珍 (16p)

## Next Steps
1. Wait for batch OCR to complete (~80 min)
2. SCP all text output to p1.lcn.tw:/home/felix/projets/alimeniverse/data/corpus/japan/
3. Port RTMDet to MLX or use lighter detection (would 10x the pipeline)
4. Fix MLX refinement for exact ONNX match (low priority - AR works well enough)
5. Search Taisho/Showa era PIDs on NDL

## Files
- `parseq_mlx.py` — MLX model, encoder ✅, decoder AR ✅, non-AR ✅, refinement ❌
- `batch_ocr_all.py` — runs NDL OCR-Lite on all pages/
- `download_ndl.py` — IIIF downloader (completed)
- `.omk/parseq-mlx-notes.md` — detailed architecture notes

## VLM 校對方案 (2026-07-22)

- Model: `qwen/qwen3.7-plus` via OpenRouter
- Endpoint: `https://openrouter.ai/api/v1`
- 用途: 木版くずし字書籍的 AI 翻刻（交叉校對 PARSeq 結果）
- 目標: 7 本木版書 ~340 頁
- 本地 qwen3.5-9b 效果不夠強，改用 API

### 待跑書目
1. tofu-hyakuchin-zokuhen-real (67p)
2. konnyaku-hyakuchin (40p)
3. kaku-keiran (43p)
4. tai-hyakuchin-real (39p)
5. kansho-hyakuchin (16p)
6. yowa-no-chazuke (35p)
7. waka-shokumotsu-honzou (84p)
