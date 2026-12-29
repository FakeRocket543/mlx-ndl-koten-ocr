# mlx-ndl-koten-ocr

MLX-accelerated **NDL Classical Japanese OCR** (RTMDet ONNX text detection + MLX PARSeq vertical text recognition), tuned for historical Japanese materials from the National Diet Library (NDL). On Apple Silicon it runs ~3.7x faster than the full-ONNX pipeline (~3.6 pages/s at 150 dpi).

Derived from [ndl-lab/ndlkotenocr_cli](https://github.com/ndl-lab/ndlkotenocr_cli) and [ndl-lab/ndlkotenocr-lite](https://github.com/ndl-lab/ndlkotenocr-lite), licensed under **CC BY 4.0** (see `LICENSE` and `NOTICE.md`).

## Key scripts
| File | Purpose |
|---|---|
| `ocr_mlx_pipeline.py` | OCR a directory of page images (`--sourcedir` → `--output`, per-page `.txt` + `.json`) |
| `parseq_mlx.py` | MLX implementation of PARSeq-tiny-NDL and NPZ weight loader (see `.omk/parseq-mlx-notes.md`) |
| `batch_ocr_mlx.py` | Multi-book batch; loads models once |
| `ocr_970458_full.py` | Full-PDF OCR via in-memory PyMuPDF rendering (150 dpi), resumable |
| `collate_970458.py` | Preliminary collation: coverage, blank/short-page & low-confidence flags, merged full/clean text |

## Usage
```bash
# Obtain model weights (*.onnx / *.npz) from upstream NDL repos first and place
# them under ndlkotenocr-lite/src/model/ (weights are gitignored).
PY=~/projets/mlx-tesseract/.venv/bin/python   # needs mlx, onnxruntime, numpy, Pillow, PyYAML, pymupdf

$PY ocr_mlx_pipeline.py --sourcedir pages/bookA --output text/ndl-bookA
$PY ocr_970458_full.py --pdf /path/to/970458.pdf --out out/970458-full
$PY collate_970458.py --dir out/970458-full --pages 2024
```

## License
CC BY 4.0 — derived from NDL Classical Book OCR by the National Diet Library (NDL Lab). See `LICENSE` and `NOTICE.md` for attribution and modification notes.

## NDL OCR-Lite v2 MLX support
`convert_v2_onnx_to_npz.py` converts the three v2 PARSeq ONNX recognizers
(24x256-30 / 24x384-50 / 24x768-100) into MLX NPZ weights; `ocr_mlx_v2.py`
implements AR decoding matching v2 ONNX; `ocr_v2_mlx.py` runs the upstream
`ndlocr-lite` v2 CLI (DEIM detector, reading order, 3-tier cascade) with MLX
recognizers in place of ONNX PARSeq.

```bash
PY2=.venv-ndlocr2/bin/python
$PY2 ocr_v2_mlx.py --sourcepdf /path/to/970458.pdf --output out/970458-v2
```

Verified on 5 sample pages: 2/5 byte-identical to v2 ONNX, 3/5 differ by 1–2 characters.
