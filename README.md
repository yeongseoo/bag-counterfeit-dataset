# 종량제 봉투 위조 판별 데이터셋

종량제 봉투의 정품/위조(변조)를 판별하기 위한 YOLO 형식 객체 탐지 데이터셋입니다.

## 데이터셋 구성

| 분류 | 이미지 수 | 비율 |
|------|-----------|------|
| train | 72 | 69.9% |
| val | 15 | 14.6% |
| test | 16 | 15.5% |
| **합계** | **103** | 100% |

## 클래스

| ID | 이름 | 설명 |
|----|------|------|
| 0 | fake | 위조(변조) 봉투 |
| 1 | real | 정품 봉투 |

## 폴더 구조

```
bag-counterfeit-dataset/
├── data/
│   ├── dataset.yaml
│   ├── train/
│   │   ├── images/   # 72장
│   │   └── labels/   # YOLO 형식 txt
│   ├── val/
│   │   ├── images/   # 15장
│   │   └── labels/
│   └── test/
│       ├── images/   # 16장
│       └── labels/
└── weights/
    └── best.pt       # 학습된 YOLOv11n 모델 (mAP50: 71.5%)
```

## 모델 정보

- 기반 모델: YOLOv11n (yolo11n.pt)
- 학습 epoch: 50
- 최고 mAP50: 71.5%
- 입력 크기: 640×640

## 사용법

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("이미지경로.jpg", conf=0.5)
results[0].show()
```

학습을 이어서 진행하려면:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="data/dataset.yaml", epochs=100, imgsz=640)
```
