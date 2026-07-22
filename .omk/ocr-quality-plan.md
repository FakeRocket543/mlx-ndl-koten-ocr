# OCR 品質驗證研究計畫

## 目的

量化評估 11,000+ 頁日文歷史文獻 OCR output 的品質，為後續 PG 導入和 BERTopic 分析提供可靠性判斷依據。

---

## 驗證方法（四層）

### Layer 1: 統計指標（全自動，幾分鐘）

對全 corpus 計算基本品質 proxy：

| 指標 | 計算方式 | 閾值 |
|------|---------|------|
| chars/page | `len(text) / n_pages` | < 50: 差, 200-800: 正常 |
| □比率 | `count('□') / len(text)` | > 10%: 有問題 |
| 重複行比率 | 連續重複行 / 總行數 | > 20%: 幻覺 |
| 短行比率 | len < 3 的行 / 總行數 | > 50%: 可能是古書碎片 |
| 平均行長 | `total_chars / n_lines` | < 5: 差, 10-40: 正常 |

→ 產出：每本書一個 quality tier (A/B/C/D)

### Layer 2: 語言學驗證（kwja-mlx，~30 min）

用 KWJA 做形態素分析，判斷 OCR output 是否為有效日語：

```python
from kwja_mlx import Analyzer
analyzer = Analyzer(quantize="q8")

for page_text in corpus:
    morphemes = analyzer.tokenize(page_text)
    
    metrics = {
        "valid_pos_ratio": count(名詞,動詞,形容詞,...) / total,
        "unknown_ratio": count(UNK/特殊) / total,
        "ner_density": count(NER entities) / len(text),
        "avg_word_length": mean(len(m.surface) for m in morphemes),
    }
```

**解讀：**
- `valid_pos_ratio` > 0.7 → 大部分是可解析的日語
- `unknown_ratio` > 0.3 → OCR 噪音太多
- `ner_density` 合理存在 → 文本有意義（地名、人名、組織名）

### Layer 3: Ground Truth 抽樣對比

**來源：NDL みんなで翻刻 dataset (52 萬行)**

- 確認我們 OCR 的書是否有對應翻刻數據
- 若有：逐行計算 CER (Character Error Rate)
- 若無：人工抽 30 頁做 blind evaluation

```python
# CER 計算
from jiwer import cer  # or simple Levenshtein
error_rate = cer(ground_truth_line, ocr_line)
# CER < 5%: 優秀
# CER 5-15%: 可用
# CER > 30%: 需重做
```

### Layer 4: LLM 判讀（可選，最貴）

用 Qwen3.5 判斷 OCR output 是否「讀得通」：

```
Prompt: "以下は明治時代の料理書のOCR結果です。
文章として意味が通るか、1-5で評価してください。
テキスト: {ocr_output}"
```

→ 大量幻覺或亂碼會得到低分

---

## 執行計畫

| Step | 工具 | 時間 | 需要 GPU |
|------|------|------|---------|
| 1. 統計指標掃描 | Python (pandas) | 2 min | ❌ |
| 2. KWJA 分詞品質 | kwja-mlx Q8 | ~30 min | ✅ (等 VLM 完) |
| 3. Ground truth 對比 | download minhon-dataset + align | 1h | ❌ |
| 4. 結果彙總 + tier 分類 | Python | 5 min | ❌ |

## 預期產出

```json
{
  "book_slug": "tougyou-binran-v1",
  "quality_tier": "B",
  "stats": {
    "chars_per_page": 380,
    "valid_pos_ratio": 0.72,
    "unknown_ratio": 0.15,
    "repeat_ratio": 0.03,
    "box_ratio": 0.02
  },
  "recommendation": "usable, some table pages need VLM redo",
  "cer_estimate": null  // no ground truth available
}
```

## 品質分級標準

| Tier | 條件 | 建議 |
|------|------|------|
| **A** | valid_pos > 0.8, CER < 10%, no hallucination | 直接使用 |
| **B** | valid_pos > 0.6, minor issues | 可用，post-process 後更好 |
| **C** | valid_pos > 0.4, significant noise | 需要 VLM 重做或過濾 |
| **D** | valid_pos < 0.4 or hallucination | 不可用，必須重做 |

## 與 BERTopic 的關係

- **Tier A/B** 的頁面直接進 BERTopic
- **Tier C** 可以進但會加噪音 — 建議 filter 後再用
- **Tier D** 排除或 VLM 重做後再納入
- 粗估：~85% 的 corpus 是 Tier A/B（明治活字），~10% 是 C，~5% 是 D

## Post-processing Pipeline（品質提升）

在驗證後、BERTopic 前，可做：

```
OCR text
  → 去除 □□□ 行
  → 去除重複行（consecutive duplicates）  
  → Unicode NFKC 正規化（全角→半角等）
  → 舊字體→新字體 mapping（可選：餘→余、藝→芸 等）
  → 短行合併（< 3 字的連續行可能是豎排分行）
  → KWJA re-tokenize → clean output
```

---

## 備註

- VLM OCR (Qwen3.5-9B) 正在背景跑，完成後也需驗證
- 法語/義大利語 corpus 品質驗證需要不同工具（spaCy + lang-specific model）
- 韓國語 corpus 目前為空，暫不需驗證

*Last updated: 2026-07-19*
