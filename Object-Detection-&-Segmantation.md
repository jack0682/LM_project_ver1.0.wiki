#  컴퓨터 비전 핵심 기술 정리: 객체 탐지 & 이미지 분할

> 이 문서는 **객체 탐지(Object Detection)** 와 **이미지 분할(Segmentation)** 기술 전반을 설명합니다.  
> 딥러닝 기반 컴퓨터 비전 분야의 핵심 개념과 대표 모델들을 **하나의 페이지에서 체계적으로** 이해할 수 있도록 구성했습니다.

---

##  1. Object Detection (객체 탐지)

###  정의

객체 탐지는 이미지 또는 비디오 프레임 내에서 다음 두 가지를 동시에 수행합니다:

1. **무엇이 있는가? (What)** – 객체의 **클래스(Class) 분류**
2. **어디에 있는가? (Where)** – 객체의 **위치(Bounding Box) 예측**

즉, 단순히 "고양이다"를 넘어서,  
"**고양이가 이 좌표에 있다**"를 정확히 찾아내는 기술입니다.

---

###  구성 요소

| 요소 | 설명 |
|------|------|
| Classification | 이미지 속 객체의 종류를 예측 |
| Localization | 객체의 위치를 Bounding Box로 예측 |
| Detection | 여러 객체를 동시에 탐지 및 위치 추정 |

---

###  1-Stage vs 2-Stage 방식

| 구분 | 설명 | 대표 모델 | 장점 | 단점 |
|------|------|-----------|------|------|
| Two-Stage | 후보 영역 제안 후, 분류 수행 | R-CNN, Fast/Faster R-CNN | 정확도 높음 | 속도 느림 |
| One-Stage | 한번에 클래스 + 위치 예측 | YOLO, SSD, RetinaNet | 빠름, 실시간 처리 | 작은 객체 성능 열세 |

---

###  대표 모델 요약

| 모델명 | 특징 |
|--------|------|
| YOLO (v1~v8) | One-Stage, 빠름, 실시간에 최적 |
| SSD | 다양한 스케일 탐지, 속도와 정확도 균형 |
| Faster R-CNN | RPN 기반 Two-Stage, 정확도 높음 |
| RetinaNet | Focal Loss 도입 → One-Stage 정밀도 개선 |

---

###  평가 지표

- **mAP (mean Average Precision)**  
  → 클래스별 AP를 평균낸 것, 전체 성능 종합 지표
- **IoU (Intersection over Union)**  
  → 예측 박스와 GT 박스의 겹치는 정도 (0~1 사이)

---

##  2. Image Segmentation (이미지 분할)

###  정의

이미지 분할은 **픽셀 단위로 의미를 할당**하는 작업입니다.  
객체를 "네모 박스"로 잡는 Detection보다 훨씬 **정밀한 위치 정보**를 제공합니다.

---

###  분할의 3가지 유형

| 유형 | 설명 | 예시 | 주요 모델 |
|------|------|------|------------|
| Semantic Segmentation | 픽셀마다 의미 클래스를 지정 (인스턴스 구분 X) | 하늘/도로/자동차 | FCN, U-Net, DeepLab |
| Instance Segmentation | 객체 각각을 픽셀 수준으로 구분 | 고양이1, 고양이2 | Mask R-CNN, YOLACT |
| Panoptic Segmentation | 위 2가지를 통합: 의미 + 인스턴스 모두 | 도로(thing), 사람1(person), 사람2(person) | Panoptic FPN, DETR, Segment Anything |

---

##  Semantic Segmentation

- **목표**: 이미지 내의 각 픽셀에 의미 있는 클래스를 부여  
  (예: "이 픽셀은 도로", "이 픽셀은 자동차")

- **대표 모델**:
  - FCN (Fully Convolutional Network)
  - U-Net (의료영상에 최적화, skip connection)
  - DeepLabv3+ (Atrous Convolution + ASPP)

- **활용 예**:
  - 자율주행 자동차의 도로 인식
  - 위성 이미지 해석
  - 의료 영상 분석 (CT/MRI 분할)

---

##  Instance Segmentation

- **목표**: 픽셀 단위 객체 구분 + 인스턴스별 분리  
  (예: 사람 A의 다리와 사람 B의 다리도 구분)

- **대표 모델**:
  - **Mask R-CNN** (Faster R-CNN + 마스크 브랜치 추가)
  - YOLACT (YOLO 기반의 실시간 인스턴스 세분화)
  - SOLO (Segmenting Objects by Locations)

- **활용 예**:
  - 스마트 CCTV에서 사람 수 카운트
  - 의료영상 내 병변 인스턴스 분리
  - 제조 품질 검사 (결함 식별)

---

##  Panoptic Segmentation

- **목표**: 이미지 내 모든 픽셀에 의미 클래스 + 인스턴스 ID를 함께 할당  
  - Thing: 객체성 있는 실체 (사람, 자동차 등)
  - Stuff: 질감/배경 등 무형(하늘, 도로, 물 등)

- **대표 모델**:
  - Panoptic FPN
  - DETR (DEtection TRansformer)
  - Segment Anything Model (SAM, by Meta AI)

- **활용 예**:
  - 자율주행 3D 맵 구성
  - AR/VR에서 현실/가상 경계 인식
  - 스마트 로봇 환경 맵핑

---

##  객체 탐지와 분할 비교

| 기준 | Object Detection | Semantic Segmentation | Instance Segmentation |
|------|------------------|------------------------|------------------------|
| 단위 | Bounding Box | Pixel | Pixel + Instance |
| 정밀도 | 중간 | 높음 | 매우 높음 |
| 실시간성 | 높음 (YOLO 등) | 중간 | 낮음 (Mask R-CNN 등) |
| 활용 | 실시간 탐지, 추적 | 정밀 인식 | 다중 객체 세분화 |

---

##  모델 훈련에 필요한 데이터

### Object Detection
- 어노테이션: 클래스 + Bounding Box 좌표
- 포맷: Pascal VOC(XML), COCO(JSON), YOLO(txt)

### Segmentation
- 어노테이션: 픽셀별 마스크 이미지 또는 PNG 라벨 맵
- 클래스 마스크, 인스턴스 마스크 구분 필요

---

##  기술 요소 및 후처리

| 기술 | 설명 |
|------|------|
| Anchor Boxes | 다양한 크기/비율의 사전 정의된 박스 |
| NMS (Non-Maximum Suppression) | 겹치는 박스 중 하나만 선택 |
| Focal Loss | 어려운 샘플 학습에 집중하는 손실 함수 (RetinaNet) |
| ROIAlign | RoI 영역을 정밀하게 추출 (Mask R-CNN) |
| ASPP | 다양한 수용 필드 크기를 조합 (DeepLab) |

---

##  참고 자료

- [YOLOv5 공식 GitHub](https://github.com/ultralytics/yolov5)
- [Detectron2 (Facebook AI)](https://github.com/facebookresearch/detectron2)
- [Segment Anything (Meta)](https://segment-anything.com/)
- [DeepLab Models (Google)](https://github.com/tensorflow/models/tree/master/research/deeplab)
- [Panoptic Segmentation Overview – Papers With Code](https://paperswithcode.com/task/panoptic-segmentation)

---

##  정리 요약

- 객체 탐지는 "무엇" + "어디" → 네모 박스로 추적
- 분할은 "무엇" + "정확히 어디(픽셀 단위)" → 정밀도 최상
- 모델 선택은 **속도 vs 정확도**, **실시간성**, **데이터 특성**에 따라 결정

---

##  Footer

> 문서 작성: [Jack Oh](https://github.com/jack0682)  
> 최종 수정일: 2025-07-01  
> CSA Vision 모듈, Object-Level Reasoning 학습 설계 기반  
> 문의 또는 제안은 [GitHub Issues](https://github.com/사용자이름/레포명/issues) 또는 Discussions 게시판에 남겨주세요.
