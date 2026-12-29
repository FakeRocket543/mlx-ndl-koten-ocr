# 授權與出處（License & Attribution）

本專案衍生自 **NDL 古典籍 OCR（ndlkotenocr_cli / ndlkotenocr-lite）**，由日本國立國會圖書館（National Diet Library, NDL Lab）以 **Creative Commons Attribution 4.0 International（CC BY 4.0）** 釋出。

- 原始授權全文：見本儲存庫 `LICENSE`（CC BY 4.0，取自 `ndlkotenocr_cli/LICENSE`）
- 原始來源：https://github.com/ndl-lab/ndlkotenocr_cli 、 https://github.com/ndl-lab/ndlkotenocr-lite
- 本儲存庫之授權：**同原始授權 CC BY 4.0**（衍生作品須標示原作者／出處、注明修改、並以相同授權釋出）

## 本儲存庫的修改
將原本 ONNX / PyTorch 的 PARSeq 文字辨識改為 **MLX 加速版**（`parseq_mlx.py` + `parseq-mlx-weights.npz`，由原 ONNX 權重轉換），搭配 RTMDet ONNX 偵測，形成 `ocr_mlx_pipeline.py`（Apple Silicon 上約 3.7× 加速）。

模型權重檔（`*.npz`、`*.onnx`）依 `.gitignore` 不納入版本控制，請依上游 NDL 專案取得後放置於 `ndlkotenocr-lite/src/model/`。
