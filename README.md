# YOLO Human Pose Estimation with Consecutive Frames

저해상도 CCTV에서 단일 프레임 기반 사람 포즈 추정이 실패하는 문제를 완화하기 위해, 시간적으로 인접한 여러 프레임을 한 번에 YOLO11x-Pose에 입력한 연구입니다.

## 구현 포인트

- 영상 프레임 추출부터 pseudo label 생성, 저해상도 변환까지 이어지는 데이터 준비 CLI
- `N`개 RGB 프레임을 `H×W×(3N)` 채널 입력으로 결합하는 검증 가능한 시간 입력 모듈
- 사전학습 첫 합성곱의 가중치를 반복·정규화해 3N 채널로 확장하는 PyTorch 유틸리티
- 논문 결과와 현재 공개 코드의 재현 가능 범위를 분리해 명시

**Tech stack:** Python, Ultralytics YOLO11-Pose, PyTorch, OpenCV, NumPy

## 연구 개요

고해상도 원본 프레임에서 YOLO11x-Pose로 pseudo ground truth를 만든 뒤 이미지를 1/8, 1/12, 1/16 크기로 축소했습니다. 기준 시스템은 한 장을 입력하고, 제안 시스템은 `N`장의 연속 프레임을 채널 방향으로 결합해 동일한 시점의 포즈를 예측합니다. 프레임 수 `N`과 간격 `Δt`를 바꾸며 Pose mAP@0.50을 비교했습니다.

| 해상도 | 단일 프레임 | 연속 프레임 최고 | `N` | `Δt` | 상대 향상 |
|---|---:|---:|---:|---:|---:|
| 1/8 (480×270) | 0.391 | 0.419 | 3 | 2 | 7.16% |
| 1/12 (320×180) | 0.212 | 0.257 | 3 | 3 | 21.23% |
| 1/16 (240×135) | 0.114 | 0.151 | 4 | 5 | 32.46% |

논문 데이터는 AI Hub의 어린이 보호구역 내 어린이 도로 보행 위험행동 영상에서 구성했습니다. 2,236개 원본 영상을 5초 단위로 나누고 각 구간 4초 시점의 포즈를 GT로 사용했으며, 검출 실패 데이터를 제외한 10,922개 샘플을 train 8,681 / validation 964 / test 1,277로 분할했습니다.

## 재현성 상태

중요: **채널 수가 3N인 입력을 Ultralytics 학습·검증 파이프라인에 연결하는 커스텀 패치가 이 저장소에는 포함되어 있지 않습니다.** 따라서 이 저장소가 제공하는 범위는 다음과 같습니다.

- 논문 데이터 준비 절차를 재현하는 정리된 CLI
- 연속 프레임을 `H×W×(3N)` 배열로 결합하는 공용 함수
- 사전학습 첫 합성곱을 3N 채널로 확장하는 PyTorch 유틸리티
- 표준 Ultralytics 단일 프레임 기준 모델 학습 CLI

정확한 논문 모델의 end-to-end 학습을 완성하려면 연구에 사용한 Ultralytics 패치 또는 동일 기능의 dataloader/trainer 구현이 추가로 필요합니다. 현재 README에는 실행이 보장되지 않는 temporal 학습 명령을 제시하지 않습니다.

## 저장소 구조

```text
.
├── paper/                  # 발표 논문 PDF
├── src/consecutive_pose/   # 시간 프레임 결합 유틸리티
├── scripts/                # 데이터 준비와 기준 모델 학습 CLI
├── tests/                  # 시간 프레임 결합 단위 테스트
├── data/                   # 데이터/manifest 형식
└── models/                 # 가중치 안내
```

## 설치

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -e .
```

GPU를 사용할 경우 CUDA 버전에 맞는 PyTorch를 먼저 설치하세요.

## 데이터 준비

### 1. 5초 구간의 4초 프레임 추출

```bash
python scripts/extract_reference_frames.py \
  --input-dir data/clips \
  --output-dir data/high_resolution/images \
  --time-seconds 4
```

### 2. 고해상도 pseudo label 생성

```bash
python scripts/generate_pseudo_labels.py \
  --images data/high_resolution/images \
  --labels data/high_resolution/labels \
  --model models/yolo11x-pose.pt
```

### 3. 저해상도 데이터셋 생성

```bash
python scripts/downscale_dataset.py \
  --images data/high_resolution/images \
  --labels data/high_resolution/labels \
  --output data/low_resolution_1_8 \
  --scale 8
```

YOLO 포즈 라벨은 정규화 좌표이므로 해상도를 줄여도 같은 라벨을 복사해 사용할 수 있습니다.

### 4. 단일 프레임 기준 모델 학습

```bash
python scripts/train_single_frame.py \
  --data data/low_resolution_1_8/pose.yaml \
  --model models/yolo11x-pose.pt \
  --imgsz 480 270 \
  --epochs 100 \
  --batch 16
```

### 5. 연속 프레임 입력 배열 확인

`data/sequence_manifest.example.jsonl`과 같은 manifest를 만든 뒤 다음 명령으로 3N 채널 배열을 생성할 수 있습니다.

```bash
python scripts/stack_sequences.py \
  --manifest data/sequence_manifest.jsonl \
  --output-dir outputs/stacked_sequences
```

생성된 `.npz`의 `frames` 배열은 `H×W×(3N)`입니다. 이를 실제 학습 배치로 읽는 부분은 누락된 Ultralytics 수정 소스와 연결해야 합니다.

## 테스트

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## 데이터 사용 주의

AI Hub 데이터는 원 라이선스와 이용약관을 따라야 하며 원본을 이 저장소에 재배포하지 않습니다. 사람과 아동이 포함된 영상이므로 공개 시 비식별화와 연구윤리 조건도 확인해야 합니다.

## 논문

[연속 영상을 활용한 YOLO 사람 포즈 추정 개선](paper/연속%20영상을%20활용한%20YOLO%20사람%20포즈%20추정%20개선%20논문집%20버전.pdf)

## 라이선스

아직 라이선스를 선택하지 않았습니다. 라이선스 파일이 추가되기 전까지 코드와 논문의 저작권은 저자에게 있으며, 재사용 허가는 별도로 받아야 합니다.
