# ViT: An Image is Worth 16x16 Words 논문 구현 (PyTorch)

> Dosovitskiy et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021
> 논문의 수식(Eq.1~4)을 `nn.MultiheadAttention` 없이 **PyTorch로 한 줄씩 직접 구현**하고, CIFAR-10/100에서 처음부터(from scratch) 학습할 수 있도록 만든 레포지토리입니다.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorBoard](https://img.shields.io/badge/TensorBoard-FF6F00?logo=tensorflow&logoColor=white)

---

## 1. 논문 요약

| 항목 | 내용 |
|---|---|
| 문제의식 | CNN의 귀납적 편향(locality, translation equivariance) 없이 순수 Transformer만으로 이미지 분류가 가능한가? |
| 핵심 아이디어 | 이미지를 P×P 패치로 자르고 각 패치를 하나의 토큰(단어)처럼 취급 → 표준 Transformer Encoder에 입력 |
| 구성 | Patch Embedding + 학습 가능한 [CLS] 토큰 + 1D Position Embedding → L개의 Pre-LN Encoder Block → MLP Head |
| 결론 | 대규모 데이터(JFT-300M)로 사전학습 시 ResNet 대비 더 적은 연산으로 SOTA. 반대로 **소규모 데이터에서는 강한 정규화/증강이 필수** |

이 레포는 "소규모 데이터(CIFAR)에서 ViT를 제대로 학습시키려면 무엇이 필요한가"에 초점을 맞춰 정규화 기법(Stochastic Depth, Label Smoothing, RandAugment, Mixup/CutMix)을 함께 구현했습니다.

## 2. 아키텍처

```mermaid
flowchart LR
    A[Image 3x32x32] --> B[Conv2d k=P s=P<br/>Patch Embedding]
    B --> C[Flatten → N x D tokens]
    C --> D[Concat CLS token]
    D --> E[+ Position Embedding]
    E --> F[Encoder Block x L]
    subgraph F[Encoder Block x L - Pre-LN]
      F1[LayerNorm] --> F2[Multi-Head Self-Attention] --> F3[+ Residual / DropPath]
      F3 --> F4[LayerNorm] --> F5[MLP GELU] --> F6[+ Residual / DropPath]
    end
    F --> G[LayerNorm]
    G --> H[CLS token]
    H --> I[Linear Head → logits]
```

## 3. 구현 포인트 (논문 ↔ 코드 매핑)

| 논문 | 코드 | 설명 |
|---|---|---|
| Eq.1 패치 선형 투영 | `vit/layers.py::PatchEmbedding` | `kernel=stride=patch_size`인 Conv2d = 패치 flatten 후 행렬곱과 수학적으로 동일 |
| Eq.1 [CLS], E_pos | `vit/model.py::ViT` | `nn.Parameter`로 학습, `trunc_normal(std=0.02)` 초기화 |
| Eq.2 MSA | `vit/layers.py::MultiHeadSelfAttention` | QKV 단일 Linear → `(3,B,H,N,Dh)` reshape → `softmax(QKᵀ/√d)V` 직접 구현 |
| Eq.3 MLP | `vit/layers.py::MLP` | Linear-GELU-Dropout-Linear |
| Pre-LN Residual | `TransformerEncoderBlock` | `x + DropPath(MSA(LN(x)))` |
| Eq.4 분류 | `ViT.forward` | 마지막 LN 후 [CLS] 토큰만 Head에 입력 |
| 해석 가능성 | `vit/attention_rollout.py` | Attention Rollout(Abnar & Zuidema, 2020)으로 패치별 기여도 시각화 |

**학습 레시피에서 신경 쓴 부분**
- **AdamW + Weight Decay 분리**: bias, LayerNorm, `pos_embed`, `cls_token`에는 weight decay 미적용
- **Linear Warmup + Cosine Decay** 스케줄러를 step 단위로 직접 구현 (`vit/scheduler.py`)
- **Stochastic Depth**: 블록 깊이에 따라 drop 확률을 선형 증가
- **Label Smoothing / RandAugment / Mixup·CutMix**: 소규모 데이터에서 ViT 과적합 완화
- **AMP(Mixed Precision) + GradScaler + Gradient Clipping**
- **체크포인트 저장/재개(`--resume`)**, TensorBoard 로깅(loss, top-1/top-5, lr)

## 4. 프로젝트 구조

```
vit-paper-implementation/
├── vit/
│   ├── layers.py            # PatchEmbedding, MHSA, MLP, DropPath, EncoderBlock
│   ├── model.py             # ViT, ViTConfig, vit_tiny / vit_small (CIFAR용)
│   ├── attention_rollout.py # Attention Rollout
│   ├── data.py              # CIFAR 파이프라인, RandAugment, Mixup/CutMix
│   ├── scheduler.py         # warmup + cosine
│   └── utils.py
├── train.py                 # 학습 (AMP, TensorBoard, checkpoint)
├── eval.py                  # classification report / confusion matrix
├── visualize_attention.py   # 어텐션 맵 시각화
├── tests/test_vit.py        # pytest: shape, patch 수, attention 합=1 검증
└── .github/workflows/ci.yml # ruff + pytest
```

## 5. 실행 방법

```bash
pip install -r requirements.txt

# 학습
python train.py --model vit_tiny --dataset cifar10 --epochs 200 --amp --randaugment --mixup --out runs/vit_tiny_c10

# TensorBoard
tensorboard --logdir runs

# 평가
python eval.py --ckpt runs/vit_tiny_c10/best.pt

# 어텐션 시각화
python visualize_attention.py --ckpt runs/vit_tiny_c10/best.pt --out attention.png

# 테스트
pytest -q
```

## 6. 실험 계획 및 결과

> 아래 표는 실험 설계입니다. 수치는 **직접 실행 후 기록**합니다. (임의의 수치를 적지 않습니다)

| 모델 | Params | 증강/정규화 | CIFAR-10 Top-1 | CIFAR-100 Top-1 |
|---|---|---|---|---|
| ViT-Tiny (P=4, D=192, L=9) | 학습 로그 출력값 | 기본(Crop+Flip) | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ViT-Tiny | 〃 | + RandAugment + Label Smoothing | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ViT-Tiny | 〃 | + Mixup/CutMix + DropPath | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ViT-Small (D=384, L=7) | 〃 | Full recipe | 직접 실행 후 기록 | 직접 실행 후 기록 |

**Ablation 계획**
1. 패치 크기(P=2/4/8)에 따른 토큰 수 vs 정확도/속도 trade-off
2. Position Embedding 제거 시 성능 변화 (논문 Appendix D.4 재현)
3. ResNet(같은 파라미터 규모, [resnet-tensorflow-implementation](https://github.com/sams452725-eng/resnet-tensorflow-implementation)) 대비 데이터 규모별 성능 비교 → 귀납적 편향의 영향 확인

## 7. 배운 점

- 이전에 Keras로 CNN(Conv/MaxPooling/GAP)을 공부하며 "왜 CNN이 이미지에 강한가"를 체감했고, ViT를 직접 구현하며 **그 귀납적 편향을 데이터 증강과 정규화로 대체해야 한다**는 논문의 메시지를 코드 레벨에서 이해했습니다.
- `reshape/permute` 순서 하나만 틀려도 헤드가 섞이는 문제를 pytest(어텐션 합=1, shape 검증)로 잡아내는 습관을 들였습니다.

## References
- Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017
- Touvron et al., *Training data-efficient image transformers (DeiT)*, ICML 2021
- Abnar & Zuidema, *Quantifying Attention Flow in Transformers*, ACL 2020
