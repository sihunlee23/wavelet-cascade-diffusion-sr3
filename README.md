<div align="center">

# 🌊 Wavelet Cascade Diffusion SR

**웨이블릿 대역을 단계별로 복원하는 4-Stage 연쇄 확산 모델 기반 얼굴 초해상화**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras_3-FF6F00?logo=tensorflow&logoColor=white) ![PyWavelets](https://img.shields.io/badge/PyWavelets-DWT-4B8BBE) ![Google Colab](https://img.shields.io/badge/Google_Colab-GPU-F9AB00?logo=googlecolab&logoColor=white)

*캡스톤 디자인 프로젝트*

</div>

---

## 📌 한눈에 보기

| 항목 | 내용 |
|---|---|
| 과제 | 32×32 저해상도 얼굴 → 64×64 고해상도 복원 (×2 Super-Resolution) |
| 기반 모델 | SR3 계열 조건부 확산 모델 (DDPM 학습 + DDIM 샘플링) |
| 핵심 아이디어 | 이미지를 한 번에 생성하지 않고 **저주파 → 고주파 웨이블릿 대역 순서로 4단계에 나눠 복원** |
| 모델 크기 | 단계별 U-Net 약 **2.77M** 파라미터 × 4 |
| 실험 규모 | 소규모 검증 실험 (얼굴 이미지 10장, 64×64) |

## 💡 아이디어

일반적인 SR 확산 모델은 노이즈에서 고해상도 이미지를 한 번에 복원합니다. 이 프로젝트는 2D 이산 웨이블릿 변환(DWT, `db2`)으로 정답 이미지를 주파수 대역별로 나누고, **굵은 형태(LL)를 먼저 맞춘 뒤 가로·세로·대각 디테일(LH → HL → HH)을 차례로 더해 가도록** 학습 목표를 4단계로 쪼갰습니다.

| 단계 | 복원 목표 (IDWT) | 조건 입력 |
|---|---|---|
| **S1** | LL | 저해상도 입력(업샘플) |
| **S2** | LL + LH | S1 결과 |
| **S3** | LL + LH + HL | S2 결과 |
| **S4** | LL + LH + HL + HH (= 원본) | S3 결과 |

```mermaid
flowchart LR
    LR["저해상도 얼굴<br/>32→64 업샘플"] --> S1["S1 확산 모델<br/>LL"]
    S1 --> S2["S2 확산 모델<br/>+ LH"]
    S2 --> S3["S3 확산 모델<br/>+ HL"]
    S3 --> S4["S4 확산 모델<br/>+ HH"]
    S4 --> HR["고해상도 결과<br/>64×64"]
```

## 🛠 구현 내용

- **전처리**: RGB 채널별 `pywt.dwt2` → 대역을 하나씩 살려 `idwt2`로 S1~S4 정답 이미지 생성
- **노이즈 스케줄**: T = 1000, 선형 β (1e-4 → 0.02)
- **네트워크**: 시간 임베딩을 곱해 주입하는 Conv 블록 기반 경량 U-Net, 노이즈 이미지와 조건 이미지를 채널 방향으로 결합해 입력, 출력 직전 skip으로 입력을 다시 결합
- **학습**: 단계마다 별도 모델, 노이즈 예측 MSE 손실, Adam(lr 8e-4). 타임스텝 구간(1000→100, 100→50, 50→10, 10→1)별로 이어서 학습하며 체크포인트 저장
- **추론 1 – 연쇄 DDIM**: 각 단계가 앞 단계 결과를 조건으로 받아 S1 → S4 순서로 샘플링
- **추론 2 – 스텝별 믹스**: 매 스텝 예측한 x₀를 앞 단계 결과와 γ<sub>t</sub> 비율로 섞어(γ: 0 → 0.55) 저주파 구조가 흔들리지 않게 고정
- **평가**: PSNR · SSIM (`skimage.metrics`)

## 📁 구조

```
wavelet-cascade-diffusion-sr/
├── notebooks/
│   └── wavelet_cascade_diffusion_sr.ipynb   # 전처리 · 4단계 학습 · 연쇄 추론 · 스텝별 믹스 추론
├── requirements.txt
└── README.md
```

## ▶️ 실행 방법

1. `requirements.txt` 설치 (Colab은 `pip install PyWavelets`만 추가하면 됩니다)
2. 노트북 첫 코드 셀에서 `PROJECT_ROOT`를 지정하고 아래처럼 데이터를 둡니다.
   ```
   PROJECT_ROOT/datasets/hr_64/          # 정답 64×64 얼굴 이미지
   PROJECT_ROOT/datasets/lr_32_to_64/    # 같은 이름의 32×32 → 64×64 업샘플 입력
   ```
3. 셀을 순서대로 실행하면 `checkpoints/S1~S4`, `results/`가 만들어집니다.

## 🔒 공개본 안내

- 얼굴 데이터셋, 학습된 가중치, 실행 결과 이미지(실존 인물 얼굴)는 **저장소에 포함하지 않았습니다.**
- 개인 Google Drive 경로는 `PROJECT_ROOT` 설정으로 바꿨습니다.

## 📚 참고

- Saharia et al., *Image Super-Resolution via Iterative Refinement (SR3)*, 2021
- Ho et al., *Denoising Diffusion Probabilistic Models*, 2020 · Song et al., *DDIM*, 2021
