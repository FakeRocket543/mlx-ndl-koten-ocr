# mlx-ndl-koten-ocr

MLX 加速版 **NDL 古典籍 OCR**（RTMDet ONNX 文字偵測 + MLX PARSeq 直排文字辨識），針對日本國立國會圖書館古典籍／明治期竪排舊字體資料，在 Apple Silicon 上約 3.7× 加速於全 ONNX 流程（150 dpi 約 3.75 頁/秒）。

衍生自 [ndl-lab/ndlkotenocr_cli](https://github.com/ndl-lab/ndlkotenocr_cli) 與 [ndl-lab/ndlkotenocr-lite](https://github.com/ndl-lab/ndlkotenocr-lite)，授權 **CC BY 4.0**（詳見 `LICENSE`、`NOTICE.md`）。

## 主要_script
| 檔案 | 用途 |
|---|---|
| `ocr_mlx_pipeline.py` | 單書 OCR（--sourcedir 圖片目錄 → --output 逐頁 `.txt`/`.json`） |
| `parseq_mlx.py` | PARSeq-tiny-NDL 的 MLX 實作與權重載入（詳見 `.omk/parseq-mlx-notes.md`） |
| `batch_ocr_mlx.py` | 多書批次，模型只載入一次 |
| `ocr_970458_full.py` | PDF 全本逐頁 in-memory 渲染（PyMuPDF 150 dpi）＋ OCR，可續跑 |
| `collate_970458.py` | 初步校訂：覆蓋率、空頁／極短頁／低信心標記、合併全文與乾淨稿 |

## 用法
```bash
# 模型權重（*.onnx / *.npz）依上游取得後放進 ndlkotenocr-lite/src/model/
PY=~/projets/mlx-tesseract/.venv/bin/python   # 需 mlx, onnxruntime, numpy, Pillow, PyYAML, pymupdf

$PY ocr_mlx_pipeline.py --sourcedir pages/bookA --output text/ndl-bookA
$PY ocr_970458_full.py --pdf /path/to/970458.pdf --out out/970458-full
$PY collate_970458.py --dir out/970458-full --pages 2024
```

## 授權
CC BY 4.0 — 衍生自 NDL 古典籍 OCR（國立國會圖書館），詳見 `LICENSE` 與 `NOTICE.md`。
