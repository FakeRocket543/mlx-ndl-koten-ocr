# Alimeniverse OCR Project Report

*Date: 2026-07-19*

---

## 成果總覽

### Corpus 規模

| 語言 | 書數 | 字數 | 來源 |
|------|------|------|------|
| 🇯🇵 日本 | 126 本 | 2,520 萬 | NDL IIIF (自己 OCR) |
| 🇫🇷 法國 | 38 本 | 3,371 萬 | Archive.org |
| 🇮🇹 義大利 | 40 本 | 2,584 萬 | Archive.org (去重後) |
| 🇩🇪🇬🇧🇺🇸🇷🇺 等 | ~100 本 | ~1.65 億 | 既有 (p1) |
| **TOTAL** | **~330 本** | **2.52 億字** | |

### 日本 corpus 明細

- 明治/大正活字料理書: 97 本 (品質 ⭐⭐⭐⭐)
- 製糖/糖業技術書: 17 本 (含 VLM OCR)
- 江戶古典籍 (木版): 12 本 (品質 ⭐⭐~⭐⭐⭐)
- Total pages downloaded: ~12,400
- Total text files: ~13,700

### MLX Model Ports

| Model | 原始 | MLX | 加速 |
|-------|------|-----|------|
| PARSeq-tiny (10M) | ONNX CPU 18.5ms | MLX non-AR 2.56ms | **7.2x** |
| TrOCR-kotenseki (99M) | PyTorch CPU 808ms | MLX functional 96ms | **8.4x** |

### OCR Pipeline 速度

| 方式 | 速度 | 用途 |
|------|------|------|
| PARSeq-lite MLX (non-AR) | 390 img/s | 明治活字 text recognition |
| RTMDet + PARSeq MLX pipeline | 3-4 pages/s | 全頁面 OCR |
| Qwen3.5-9B VLM (llama.cpp) | ~3 pages/min | 表格/統計/古書 |
| TrOCR MLX (greedy) | 10 img/s | 古典籍崩し字 |

---

## 技術成就

### 1. PARSeq MLX Port
- ONNX → MLX 權重轉換完成
- Encoder 完全 match (<1e-4 error)
- Non-AR decode 一次出 101 位，無需 AR loop
- Decoder 的 5D reshape + perm=[3,1,2,0,4] 謎團完全解開

### 2. TrOCR MLX Port  
- PyTorch → MLX functional forward 實作
- ViT encoder (86.7M) + RoBERTa decoder (12.5M) + bridge
- Greedy decode 與 PyTorch 100% argmax match
- Vocab 5000 (NDL 自訓 RoBERTa tokenizer)

### 3. VLM OCR Pipeline
- Qwen3.5-9B Q4_K_M + mmproj via llama-mtmd-cli
- repeat-penalty 1.3~1.5 解決大部分重複問題
- 目次/數字表品質優秀，散文/複雜表格仍有極限

### 4. NDL 全面掃描
- PID 848977-849188 (明治食書): exhausted ✅
- PID 960000-1400000 (製糖): exhausted ✅
- PID 2533000-2550000 (古典籍): 找到 12 本 ✅
- 使用 4 台遠端主機 (beta/hk/dev/lcn.tw) 平行掃描

### 5. Corpus 校訂
- 94 本 PID/title 全數核對通過
- 6 本命名錯誤修正（非食品書刪除、重複刪除）
- 確認 NDL IIIF 上無《料理物語》《卵百珍》

---

## 待解決問題

### P1 (High) — VLM OCR 品質

**問題：** 65 頁仍有重複/幻覺（6% 壞頁率）

**原因：** Qwen3.5-9B Q4 能力天花板。複雜表格和長散文會觸發 repetition loop，即使 penalty 1.5 也壓不住。

**解法選項：**
- [ ] A. 用 Gemini 2.5 Flash Lite 重跑 (~$0.07, 5min)
- [ ] B. 用更大模型 (Qwen3-VL-32B 或 Qwen3.5-27B)
- [ ] C. Post-process: 偵測重複 pattern 截斷 + 保留前半段有效內容
- [ ] D. 標記為 low-confidence，導入 PG 時標註品質 tier

### P2 (Medium) — 古典籍 OCR 品質

**問題：** 12 本江戶木版書用 PARSeq-lite 品質僅 ⭐⭐，用 TrOCR 也有限。

**原因：** 崩し字/變體假名超出所有 fine-tuned OCR 模型的能力。

**解法選項：**
- [ ] A. Gemini Flash API 重跑（它號稱支援 rare/ancient characters）
- [ ] B. 用 VLM (Qwen3.5-9B) + 日文古文 prompt 重跑
- [ ] C. 接受現狀（這些書本來就是 corpus 中最難的部分）
- [ ] D. 找 KuroNet 等專門的崩し字 OCR model

### P3 (Medium) — PG + MCP 化

**問題：** Corpus 目前是 flat files on disk，沒有結構化查詢能力。

**計畫已寫：** `.omk/pg-mcp-plan.md`

**待決策：**
- [ ] PG 跑在 p1？本地？
- [ ] 圖片服務方式
- [ ] Embedding model 和跑的位置
- [ ] MCP 部署方式 (stdio/SSE)

### P4 (Low) — MLX PARSeq Refinement

**問題：** Non-AR decode 與 ONNX AR+refinement 有 ~3% token 差異。

**原因：** PARSeq 的 cloze mask refinement iteration 實作中 mask 邏輯有 bug。

**影響：** 實用影響極小（non-AR 已足夠好），但完美主義者會想修。

**解法：** Trace ONNX decoder graph 的 cloze mask interaction，修正 `parseq_mlx.py` 的 refinement 路徑。

### P5 (Low) — Gallica 法國文獻補充

**問題：** Gallica API 目前全面 403/blocking。

**原因：** Bot detection / rate limiting。之前的 10 本是早期抓的。

**解法選項：**
- [ ] A. 等 Gallica 解封（可能是暫時性的）
- [ ] B. 用 Playwright + residential proxy
- [ ] C. 已有 38 本法國書（from Archive.org），暫時夠用

### P6 (Low) — GitHub/HuggingFace 公開

**問題：** MLX port (PARSeq + TrOCR) 值得公開但需要整理。

**需要做的：**
- [ ] 重構 `trocr_mlx.py` 從 functional → proper nn.Module
- [ ] 寫 README + 用法範例 + benchmark 表格
- [ ] 上傳 .npz weights 到 HuggingFace
- [ ] License 確認 (NDL CC-BY 4.0 → 衍生物可公開)

### P7 (Future) — 韓國文獻

**問題：** `data/corpus/korea/` 目前為空。

**狀況：** itkc.or.kr 有 음식디미방 等古文，但：
- 原文 (漢文) 是 PD
- 現代韓文翻譯有版權
- 需要 Playwright + anti-scraping bypass

---

## 技術筆記

### VLM OCR 最佳參數 (Qwen3.5-9B)

```bash
llama-mtmd-cli \
  -m Qwen3.5-9B-Q4_K_M.gguf \
  --mmproj mmproj-F16.gguf \
  --image page.jpg \
  -p "/no_think\nOCR。原文通り出力。" \
  -n 768 \
  --temp 0 \
  --repeat-penalty 1.5 \
  -ngl 99
```

### 成本比較結論

| 場景 | 建議 |
|------|------|
| 明治活字 bulk OCR | 本地 PARSeq-lite (免費, 3-4p/s) |
| 表格/統計/古書 (<500p) | Gemini 2.5 Flash Lite ($0.20/千頁) |
| 表格/統計 大量 (>5000p) | 本地 VLM + post-process |
| 新增少量書 | Gemini Flash Lite 最省事 |

### JMMMU-Pro Benchmark 啟示

- 閉源 (Gemini/GPT): 83-87%
- 開源最強 (Qwen3-VL-8B): 47%
- 本地 Qwen3.5-9B: ~45% 等級
- 差距 40 分，純 OCR 能力是必要但不充分條件

---

## 檔案位置

| 項目 | 路徑 |
|------|------|
| 本地工作目錄 | `/Users/fl/projets/alimeniverse-ocr/` |
| 遠端 corpus | `p1.lcn.tw:/home/felix/projets/alimeniverse/data/corpus/` |
| PARSeq MLX | `parseq_mlx.py` + `ndlkotenocr-lite/src/model/parseq-mlx-weights.npz` |
| TrOCR MLX | `trocr_mlx.py` + `ndlkotenocr_cli/src/text_kotenseki_recognition/model-ver2/trocr-mlx-weights.npz` |
| Qwen3.5-9B VLM | `models/qwen3.5-9b/` |
| Project plans | `.omk/pg-mcp-plan.md`, `.omk/ocr-quality-plan.md` |
| State | `.omk/state.md` |

---

*Next action: 決定 P1 解法（65 壞頁），然後推進 P3（PG + MCP）*
