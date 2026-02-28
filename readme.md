# 🫀 EdgeCardio - Lightweight ECG Classification for Raspberry Pi 5

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-1.14-green.svg)](https://onnx.ai/)

Edge-optimized deep learning solution for 12-lead ECG classification on Raspberry Pi 5, targeting the **PhysioNet Challenge 2025** constraints.

---

## 📊 Performance Summary

| Metric | Target | Result | Status |
|--------|--------|--------|--------|
| **Macro-AUC** | > 0.85 | **0.9046** | ✅ +6.4% |
| **Latency** | < 200 ms | **1.82 ms** | ✅ 110x faster |
| **Model Size** | < 100 MB | **1.08 MB** | ✅ 93x smaller |
| **Parameters** | Minimal | **270,628** | ✅ Ultra-lightweight |

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/yourusername/ecg-edge.git
cd ecg-edge
pip install -r requirements.txt
```

### 2. Download PTB-XL Dataset

```bash
wget https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1.zip
unzip ptb-xl-*.zip -d data/raw/
```

### 3. Preprocess Data

```bash
python src/preprocessing.py
```

### 4. Train Model

```bash
python src/train.py
```

### 5. Export to ONNX

```bash
python src/export.py
```

### 6. Benchmark on Raspberry Pi

```bash
# On Raspberry Pi 5
python raspberry_pi/benchmark.py
```

---

## 📁 Project Structure

```
ecg-edge/
├── data/               # Dataset (PTB-XL)
├── models/             # Trained models (.pth, .onnx)
├── notebooks/          # EDA notebook
├── src/                # Source code
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   └── export.py
├── raspberry_pi/       # Edge deployment scripts
│   ├── inference.py
│   └── benchmark.py
└── config/             # Configuration files
```

---

## 🎯 Model Architecture

**LightECGNet** - Multimodal CNN + MLP

- **CNN Branch**: Processes 12-lead ECG signals (1000 timesteps)
  - Depthwise-separable convolutions (8x fewer params)
  - Residual connections
  - Global average pooling
  
- **MLP Branch**: Processes demographics (age, sex, weight, etc.)

- **Fusion Head**: Combines both modalities for final classification

**Output**: 5 diagnostic classes (NORM, MI, STTC, CD, HYP)

---

## 📹 Video Demonstration

[Link to 3-5 min demo video showing real-time inference on Raspberry Pi 5]

---



## 📄 License

MIT License - See `LICENSE` file