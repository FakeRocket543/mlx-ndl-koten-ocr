#!/usr/bin/env python3
"""NDL OCR-Lite v2 with MLX PARSeq recognizers (drop-in for `ndlocr-lite` CLI).

Uses upstream v2 ocr.py (DEIM detector, reading order, 3-tier cascade, TCY)
but replaces ONNX PARSeq inference with MLX AR decode (`ocr_mlx_v2.py`).
Weights converted by `convert_v2_onnx_to_npz.py` (gitignored *.npz).

Usage:
    .venv-ndlocr2/bin/python ocr_v2_mlx.py --sourcedir DIR --output OUT
"""
import sys
from pathlib import Path
from yaml import safe_load

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr as v2_ocr
from ocr_mlx_v2 import MLXPARSeqV2Recognizer

BASE = Path(__file__).resolve().parent
CHARLIST = list(safe_load(open(
    BASE / '.venv-ndlocr2/lib/python3.12/site-packages/config/NDLmoji.yaml',
    encoding='utf-8'))['model']['charset_train'])
MODEL_DIR = BASE / 'ndlkotenocr-lite/src/model'

TIERS = {
    '24x256': (256, 31),
    '24x384': (384, 51),
    '24x768': (768, 101),
}


def get_mlx_recognizer(args, weights_path=None):
    path = Path(weights_path or args.rec_weights)
    parts = path.stem.split('-')
    # stem: parseq-ndl-24x384-50-tiny-... -> parts[2]=24x384, parts[3]=50
    npz = MODEL_DIR / f'parseq-v2-{parts[2]}-{parts[3]}-mlx.npz'
    w, steps = TIERS[parts[2]]
    print(f'[MLX] recognizer {w}x24 steps={steps} <- {npz.name}', flush=True)
    return MLXPARSeqV2Recognizer(str(npz), CHARLIST, w, steps, batch_size=20)


if __name__ == '__main__':
    cache = Path.home() / 'Library/Caches/ndlocr-lite/models/v2'
    defaults = [
        '--det-weights', str(cache / 'deim-s-1024x1024-261124.onnx'),
        '--rec-weights30', str(cache / 'parseq-ndl-24x256-30-tiny-499epoch-261124.onnx'),
        '--rec-weights50', str(cache / 'parseq-ndl-24x384-50-tiny-278epoch-261124.onnx'),
        '--rec-weights', str(cache / 'parseq-ndl-24x768-100-tiny-153epoch-261124.onnx'),
        '--rec-classes', str(BASE / '.venv-ndlocr2/lib/python3.12/site-packages/config/NDLmoji.yaml'),
        '--det-classes', str(BASE / '.venv-ndlocr2/lib/python3.12/site-packages/config/ndl.yaml'),
    ]
    sys.argv = [sys.argv[0]] + defaults + sys.argv[1:]
    v2_ocr.get_recognizer = get_mlx_recognizer
    v2_ocr.main(download_models=False)
