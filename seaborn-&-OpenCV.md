<html>
<body>
<!--StartFragment--><html><head></head><body>
<hr>
<h1> 데이터 시각화 및 컴퓨터 비전 라이브러리 정리</h1>
<hr>
<h2>1. Seaborn</h2>
<blockquote>
<p><strong>Matplotlib을 기반으로 한 고급 데이터 시각화 라이브러리</strong><br>
Pandas와의 높은 호환성, 통계적 그래프 표현에 최적화됨.</p>
</blockquote>
<h3>특징</h3>
<ul>
<li>
<p><code inline="">matplotlib</code>보다 간결한 문법</p>
</li>
<li>
<p><code inline="">pandas</code> DataFrame 기반 입력 지원</p>
</li>
<li>
<p>기본 스타일이 세련되어 시각적으로 직관적</p>
</li>
<li>
<p>통계적 분석이 포함된 시각화 기능 내장</p>
</li>
</ul>
<h3>주요 그래프 유형</h3>

그래프 종류 | 설명
-- | --
Heatmap | 값의 크기를 색상의 농도로 표현 (ex: 상관계수 시각화)
Box Plot | 데이터 분포, 중앙값, 이상치를 함께 확인
Scatter Plot | 두 변수 간의 관계 및 분포 확인
Bar Plot | 범주형 데이터의 평균/합계 비교 시 유용
Violin Plot | Box Plot에 커널 밀도 추정치를 더한 형태


<hr>
<h2>🔗 참고</h2>
<ul>
<li>
<p><a href="https://seaborn.pydata.org/">Seaborn Docs</a></p>
</li>
<li>
<p><a href="https://docs.opencv.org/">OpenCV Docs</a></p>
</li>
<li>
<p><a href="https://plotly.com/python/">Plotly Docs</a></p>
</li>
</ul>
<hr>
<p>필요하다면 이 자료를 Markdown 형태로 <code inline="">.md</code> 파일로 변환하거나 발표용 슬라이드 요약도 만들어드릴 수 있습니다. 원하시나요?</p></body></html><!--EndFragment-->
</body>
</html>아래는 Seaborn, OpenCV, Plotly에 대한 내용을 체계적으로 정리한 버전입니다. 이 내용은 보고서나 강의자료, 깃허브 문서 등에 바로 활용할 수 있도록 **카테고리별 정리, 불필요한 이모지 정리, 용도별 비교**를 포함한 구조로 구성했습니다.

---

#  데이터 시각화 및 컴퓨터 비전 라이브러리 정리

---

## 1. Seaborn

> **Matplotlib을 기반으로 한 고급 데이터 시각화 라이브러리**
> Pandas와의 높은 호환성, 통계적 그래프 표현에 최적화됨.

### 특징

* `matplotlib`보다 간결한 문법
* `pandas` DataFrame 기반 입력 지원
* 기본 스타일이 세련되어 시각적으로 직관적
* 통계적 분석이 포함된 시각화 기능 내장

### 주요 그래프 유형

| 그래프 종류           | 설명                               |
| ---------------- | -------------------------------- |
| **Heatmap**      | 값의 크기를 색상의 농도로 표현 (ex: 상관계수 시각화) |
| **Box Plot**     | 데이터 분포, 중앙값, 이상치를 함께 확인          |
| **Scatter Plot** | 두 변수 간의 관계 및 분포 확인               |
| **Bar Plot**     | 범주형 데이터의 평균/합계 비교 시 유용           |
| **Violin Plot**  | Box Plot에 커널 밀도 추정치를 더한 형태       |

### 사용 예시

```python
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

df = sns.load_dataset('tips')
sns.boxplot(x='day', y='total_bill', data=df)
plt.show()
```

---

## 2. OpenCV

> **Open Source Computer Vision Library (C++) 기반의 컴퓨터 비전 라이브러리**
> 실시간 이미지 및 동영상 처리에 최적화, Python 인터페이스 제공

### 주요 특징

* 다양한 영상처리 알고리즘 포함 (엣지, 필터, 변환 등)
* 얼굴 인식, 모션 추적, 객체 탐지 등 고급 컴퓨터 비전 기능 지원
* 딥러닝 프레임워크(Caffe, TensorFlow 등)와의 연동 가능
* 실제 로봇 비전, 감시 카메라, 증강현실 등 다양한 응용 분야 활용

### 주요 기능

| 기능          | 설명                                                 |
| ----------- | -------------------------------------------------- |
| **이미지 입출력** | 이미지 불러오기, 저장, 색상 변환 (`cv2.imread`, `cv2.cvtColor`) |
| **엣지 검출**   | Canny, Sobel, Laplacian 등 다양한 엣지 탐지 알고리즘           |
| **특징점 검출**  | ORB, SIFT, SURF 등을 통한 keypoint 및 descriptor 추출     |
| **얼굴 인식**   | Haar Cascade 기반의 사람 얼굴 탐지 기능                       |
| **객체 추적**   | KCF, CSRT, MOSSE 등 다양한 트래커 제공                      |

### 사용 예시

```python
import cv2

img = cv2.imread('image.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 100, 200)
cv2.imshow('Edges', edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

## 3. Plotly

> **인터랙티브한 웹 기반 시각화를 지원하는 라이브러리**
> HTML, Dash 등과의 연동이 쉬워 시각화 앱 제작에도 적합

### 주요 특징

* 정적 이미지뿐만 아니라 마우스 인터랙션 가능한 **동적 그래프 생성**
* **Jupyter Notebook / 웹 브라우저 기반 시각화** 가능
* Pandas와의 호환성 뛰어남
* 시계열 데이터, 대규모 데이터 시각화에 적합

### 대표 시각화 유형

| 그래프                      | 설명                        |
| ------------------------ | ------------------------- |
| **Scatter, Line, Bar**   | 기본 2D 그래프 (줌, 팬, 툴팁 등 가능) |
| **Heatmap**              | 대규모 행렬 시각화에 적합            |
| **Choropleth Map**       | 지도 기반 데이터 시각화             |
| **3D Scatter / Surface** | 3차원 데이터 표현                |
| **Dash 연동**              | 대시보드 형태로 시각화 웹앱 구성 가능     |

### 사용 예시

```python
import plotly.express as px

df = px.data.iris()
fig = px.scatter(df, x='sepal_width', y='sepal_length', color='species')
fig.show()
```

---

##  요약 비교

| 항목     | Seaborn               | OpenCV                      | Plotly               |
| ------ | --------------------- | --------------------------- | -------------------- |
| 주 용도   | 통계적 데이터 시각화           | 이미지/영상 처리                   | 동적 시각화 및 대시보드        |
| 인터랙션   |  없음                  |  없음                        |  있음                 |
| 설치 방식  | `pip install seaborn` | `pip install opencv-python` | `pip install plotly` |
| 대상 데이터 | 표, 숫자형 데이터            | 이미지, 영상                     | 웹 기반 시각화             |
| 응용 예   | 분석 리포트, 논문            | 로봇 비전, 감시 시스템               | 분석 앱, 데이터 포털         |

---

##  참고

* [[Seaborn Docs](https://seaborn.pydata.org/)](https://seaborn.pydata.org/)
* [[OpenCV Docs](https://docs.opencv.org/)](https://docs.opencv.org/)
* [[Plotly Docs](https://plotly.com/python/)](https://plotly.com/python/)

---

필요하다면 이 자료를 Markdown 형태로 `.md` 파일로 변환하거나 발표용 슬라이드 요약도 만들어드릴 수 있습니다. 원하시나요?