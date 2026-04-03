# 🚀 Springback AI Compensation System 

> 현업 금형 설계 및 CAE 해석(Autoform 등) 과정에서 발생하는 스프링백(Springback) 현상을 딥러닝으로 예측하고, 반대 방향으로 변형량을 상쇄시킨 역보정 3D 데이터(.xyz)를 생성하는 AI 파이프라인입니다.

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3D_Viz-3F4F75?logo=plotly&logoColor=white)

---

## ✨ 주요 기능 (Key Features)

1. CAD 원본 유지 파싱 (PythonOCC)
   - `.step` / `.stp` 파일을 로드하여 곡면의 해상도를 잃지 않고 100% 원본 해상도의 포인트(XYZ) 및 법선 벡터(Normal) 추출.
2. 공간 인지 하이브리드 AI 아키텍처 (`HybridGraphEncoderMLP`)
   - 단순 점 단위 예측의 한계를 넘어, `cKDTree`를 활용해 이웃한 32개 점의 곡률과 맥락(Context)을 이해하는 Patch 기반 그래프 인코더 적용.
3. 데스크톱 설치 없이 웹 브라우저에서 구동
   - 반투명한 원본 금형(Silver Mesh)과 AI가 예측한 역보정 컬러맵(Jet PointCloud)을 한 화면에 오버레이(Overlay)하여 직관적인 오차 분석 제공.
4. `.xyz` 역보정 데이터 다운로드 지원

---
## ⚙️ 설치 및 실행 방법 (Getting Started)

`pythonocc-core` 라이브러리의 의존성 충돌을 방지하기 위해 **반드시 Conda 가상환경**에서 설치를 진행해 주세요.

### 1. 가상환경 생성 및 활성화
```bash
conda create -n springback_ai python=3.10
conda activate springback_ai
```

### 2. PythonOCC 설치 (필수)
```bash
conda install -c conda-forge pythonocc-core=7.9.0
```

### 3. 필수 라이브러리 설치
```bash
pip install -r requirements.txt
```

### 4. 웹 대시보드 실행
```bash
streamlit run app.py
```

---
## 💡 사용 방법 (How to use)
   - [Data 준비] configs/default.yaml 파일에 모델 가중치(.pth)와 스케일러(.pkl) 파일의 위치가 올바르게 지정되어 있는지 확인합니다.

   - [업로드] Streamlit 대시보드 좌측 사이드바에서 보정하고자 하는 금형(/data/raw/a_before.stp) 파일을 드래그 앤 드롭으로 업로드합니다.

   - [예측 및 보정] ⚙️ AI 역보정 실행 버튼을 클릭합니다.

   - [결과 확인] 원본 형상 대비 각 부위가 얼마나 변형되었는지 3D 시각화로 확인하고, 하단의 📥 다운로드 버튼을 통해 역설계용 데이터를 확보합니다.




