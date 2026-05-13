$ cat <<'DOCEOF' > /home/user/README.md
# Real-Time Anomaly Detection in Biomedical Signals

A machine learning pipeline for real-time heart sound (PCG) anomaly detection, developed as a Final Year Project at Hong Kong Baptist University (2026). The system reproduces and extends top-performing methods from the 2016 PhysioNet/CinC Challenge, achieving clinical-grade sensitivity within a strict real-time latency budget.

---

## Overview

Cardiovascular diseases remain a leading cause of mortality worldwide. Manual auscultation is subjective and operator-dependent. This project automates phonocardiogram (PCG) classification using a lightweight CRNN architecture enhanced with domain-adversarial training, enabling continuous screening without manual segmentation.

**Task:** Binary classification — Normal vs. Abnormal heart sounds  
**Dataset:** PhysioNet/CinC 2016 Challenge (Databases A–F, 3,153 recordings)  
**Constraint:** End-to-end inference < 500 ms per sliding window segment

---

## Key Results

| Metric | Stratified CV | External Test |
|--------|--------------|---------------|
| AUC | 0.9717 | 0.9430 |
| Accuracy | 0.9089 | 0.8711 |
| Sensitivity | 0.8835 | 0.7959 |

**Real-time performance (5-fold CV average):**

| Stage | Latency (ms) |
|-------|-------------|
| Preprocessing | 8.72 |
| Feature Extraction | 9.04 |
| Model Inference | 73.46 |
| **Total** | **91.22** |

P99 latency: 56.00 ms — over 99% of segments processed in under 60 ms.

---

## Architecture: DANN-CRNN

The proposed model combines three components:

- **Multiband Mel-Spectrogram frontend** — Signal split into three frequency bands (25–90 Hz, 90–200 Hz, 200–400 Hz), each converted to a 64-band Mel-spectrogram and stacked as a 3-channel tensor
- **Lightweight CRNN backbone** — Convolutional layers with Squeeze-and-Excitation (SE) blocks for channel recalibration; frequency-only pooling preserves the temporal axis for the downstream LSTM
- **Domain-Adversarial Neural Network (DANN)** — Gradient Reversal Layer (GRL) pushes the feature extractor to learn device-agnostic representations, reducing domain shift across recording sites

```
Input PCG Signal
      │
      ▼
Bandpass Filter (25–400 Hz, 2nd-order Butterworth)
      │
      ▼
3-Band Mel-Spectrogram (T × F × 3)
      │
      ▼
CNN + SE Blocks  ──►  Domain Classifier (via GRL)
      │
      ▼
Bi-LSTM (256 → 128 units)
      │
      ▼
Binary Output: Normal / Abnormal
```

---

## Preprocessing Pipeline

1. Resample all recordings to 1,000 Hz
2. Bandpass filter: 2nd-order Butterworth, 25–400 Hz
3. Spike removal via amplitude clipping at standard-deviation threshold
4. Sliding window: 1.5-second segments, 0.5-second hop
5. Per-band CMVN (cepstral mean and variance normalization)

---

## Training Strategy

- **Loss function:** Binary Focal Loss (α = 0.75, γ = 2) to address severe class imbalance
- **Optimizer:** Adam, initial lr = 0.001 with decay schedule
- **Consistency regularization:** Feature embeddings of clean and noise-augmented spectrograms are penalized for divergence (White, Pink, Brown, Band-limited noise)
- **Augmentation:** SpecAugment, channel amplitude jitter
- **Evaluation:** Stratified 5-fold cross-validation + Leave-One-Database-Out (LODO)
- **Inference:** TFLite Float16 quantization for reduced latency

---

## Comparison with Baselines

| Model | Mean AUC (CV) | Sensitivity | Mean Latency (ms) |
|-------|--------------|-------------|-------------------|
| **DANN-CRNN (ours)** | **0.9717** | **0.8835** | 91.22 |
| Baseline 1 (AdaBoost + CNN) | 0.8321 | 0.6012 | 252.4 |
| Baseline 2 (CNN-LSTM) | 0.8826 | 0.5962 | 85.66 |
| Baseline 3 (Lightweight CNN) | 0.9197 | 0.7123 | 70.76 |

The proposed model achieves the highest AUC and sensitivity while maintaining latency well within the 500 ms real-time budget.

---

## Tech Stack

- **Language:** Python 3.9
- **Frameworks:** TensorFlow 2.10, Keras
- **Signal Processing:** Librosa, SciPy, NumPy
- **Hardware:** NVIDIA GeForce RTX 3060 (12 GB VRAM)
- **Inference:** TFLite Float16

---

## Limitations

Under Leave-One-Database-Out (LODO) evaluation, mean AUC drops from 0.9717 to 0.5960, highlighting the challenge of cross-domain generalization across different recording devices and clinical environments. Sensitivity is maintained at 0.6398 under LODO, outperforming the lightweight baseline (0.5251).

---

## References

1. Potes et al. (2016) — Ensemble of feature-based and deep learning-based classifiers, PhysioNet/CinC Challenge
2. Latifi et al. (2024) — Multi-Branch Deep Convolutional Network and LSTM-CNN
3. Ganin & Lempitsky (2015) — Unsupervised Domain Adaptation by Backpropagation
4. Lin et al. (2017) — Focal Loss for Dense Object Detection
5. PhysioNet/CinC 2016 Challenge Dataset — https://physionet.org/content/challenge-2016/1.0.0/
DOCEOF
echo "Done"
