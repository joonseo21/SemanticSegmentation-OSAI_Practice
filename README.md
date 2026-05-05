# Project 01 — Semantic Segmentation (Pascal VOC)

EfficientNet-B4 backbone + FPN-ASPP neck + DeepLabV3+ decoder 기반의 Pascal VOC 21-class semantic segmentation 모델.

---

## 의존성 설치

```bash
pip install -e .
# FLOPs 측정에 추가로 필요
pip install onnx onnx-tool onnxscript
```

---

## 데이터 준비

TorchVision이 VOC2012를 자동으로 다운로드합니다. `--data-root`로 지정한 경로에 저장됩니다.

```
<data-root>/
└── VOCdevkit/
    └── VOC2012/
        ├── JPEGImages/
        ├── SegmentationClass/
        └── ImageSets/Segmentation/
```

MS-COCO를 추가 학습 데이터로 사용하려면:
```
<coco-root>/
├── train2017/
└── annotations/
    └── instances_train2017.json   # or filtered JSON via filter_coco.py
```

---

## 학습

```bash
cd src
python train.py \
    --data-root /path/to/data \
    --epochs 200 \
    --batch-size 8 \
    --lr 1e-3 \
    --neck-channels 128 \
    --ema-decay 0.9999 \
    --ckpt-dir ../checkpoints \
    --wandb-project EfficientNet-B4 \
    --wandb-entity <your-wandb-entity>
```

COCO 추가 학습:
```bash
python train.py \
    --data-root /path/to/data \
    --coco-root /path/to/coco \
    --coco-ann-file /path/to/filtered_coco.json \
    ...
```

체크포인트에서 재개:
```bash
python train.py --data-root /path/to/data --resume ../checkpoints/best.pth ...
```

---

## 평가 (Validation mIoU)

```bash
cd src
python evaluate.py \
    --data-root /path/to/data \
    --ckpt ../checkpoints/model.pth \
    --batch-size 8 \
    --neck-channels 128
```

---

## 추론 (제출 결과 재현)

`submit/img/` 폴더의 이미지를 읽어 `submit/pred/`에 예측 마스크를 저장합니다.  
입출력 파일명은 동일합니다 (예: `0001.jpg` → `0001.png`).

```bash
cd src
python predict.py \
    --img-dir ../submit/img \
    --ckpt ../checkpoints/model.pth \
    --out-dir ../submit/pred \
    --neck-channels 128 \
    --batch-size 8
```

---

## FLOPs 측정

```bash
pip install onnx onnx-tool onnxscript
```

`main.ipynb`의 마지막 셀을 실행하면 입력 크기 `(1, 3, 480, 640)` 기준 GFLOPs를 측정합니다.

또는 스크립트에서 직접 측정:

```python
import torch, onnx, onnx_tool
from src.model import Segmentor

model = Segmentor(neck_channels=128, pretrained=False).eval()
dummy = torch.randn(1, 3, 480, 640)
torch.onnx.export(model, dummy, "model.onnx", opset_version=17,
                  input_names=["input"], output_names=["output"])
onnx_tool.model_profile("model.onnx")
```