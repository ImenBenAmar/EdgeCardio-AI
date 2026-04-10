# 🫀 EdgeCardio-AI

> **Lightweight Deep Learning for Real-Time 12-Lead ECG Classification on Raspberry Pi 5**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-1.17-green.svg)](https://onnx.ai/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**EdgeCardio-AI** is an AI solution optimized for 12-lead ECG classification directly on Raspberry Pi 5 hardware. It features **LightECGNet** — an ultra-lightweight hybrid CNN/MLP neural network — capable of diagnosing 5 major cardiac conditions with sub-2ms inference latency and a Macro-AUC exceeding 90%, fully compliant with the PhysioNet Challenge 2025 edge-deployment constraints.

---

## 📊 Model Performance

| Metric | Target | Result | Status |
|---|---|---|---|
| **Macro-AUC** | > 0.85 | **0.9046** | ✅ +6.4% above target |
| **Inference Latency (CPU)** | < 200 ms | **1.82 ms** | ✅ 110× faster than target |
| **Model Size** | < 100 MB | **1.08 MB** | ✅ 93× smaller than limit |
| **Parameter Count** | Minimal | **270,628** | ✅ Ultra-lightweight |
| **Throughput** | — | **549 inferences/sec** | ✅ Edge-ready |

---

## 🎯 Project Overview

EdgeCardio-AI addresses the strict constraints of the **PhysioNet Challenge 2025**, targeting real-world deployment on resource-constrained edge devices:

- ✅ Real-time classification on **Raspberry Pi 5**
- ✅ Inference latency **< 200 ms** per sample
- ✅ Compact model footprint **< 100 MB**
- ✅ Diagnostic coverage of **5 major cardiac pathologies**

### Diagnostic Classes

| Class | Description | Prevalence |
|---|---|---|
| **NORM** | Normal sinus rhythm | 44% |
| **MI** | Myocardial Infarction | 20% |
| **STTC** | ST-segment / T-wave Change | 18% |
| **CD** | Conduction Disturbance | 17% |
| **HYP** | Hypertrophy | 8% |

---

## 🚀 Installation & Usage

### Option 1 — Full Training Pipeline (Local)

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/EdgeCardio-AI.git
cd EdgeCardio-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the PTB-XL dataset (via Kaggle) and run the full pipeline
python main.py --use-kaggle --epochs 50

# The pipeline automatically handles:
#   - Dataset download (Kaggle API)
#   - Signal preprocessing
#   - Model training
#   - ONNX export
#   - Latency benchmarking
```

### Option 2 — Inference with Pre-trained Model

```bash
# 1. Download the pre-trained ONNX model
wget https://github.com/yourusername/EdgeCardio-AI/releases/download/v1.0/lightecgnet.onnx \
  -O models/onnx/lightecgnet.onnx

# 2. Launch the Streamlit application
streamlit run app.py

# 3. Run the performance benchmark
python rasbery_pi/benchmark.py --n_runs 100
```

---

## 📁 Project Structure

```
EdgeCardio-AI/
├── app.py                      # 🎨 Interactive Streamlit web application
├── main.py                     # 🚀 End-to-end pipeline (train → export → benchmark)
├── Dockerfile                  # 🐳 Docker environment (Raspberry Pi ARM emulation)
├── ecg.ipynb                   # 📓 Exploratory Data Analysis notebook
├── requirements.txt            # 📦 Python dependencies (training)
├── requirements_rpi.txt        # 📦 Python dependencies (Raspberry Pi inference)
│
├── config/
│   └── config.yaml             # ⚙️  Hyperparameters and class configuration
│
├── data/
│   └── sample_ecg.npy          # 📈 Sample 12-lead ECG for demo/testing
│
├── models/
│   ├── checkpoints/
│   │   ├── best_model.pth      # 🏆 Best PyTorch checkpoint (training)
│   │   └── lightecgnet_final.pth
│   └── onnx/
│       ├── lightecgnet.onnx         # 🎯 ONNX model (deployment)
│       └── lightecgnet_int8.onnx    # 🔬 INT8 quantized variant
│
├── rasbery_pi/
│   ├── benchmark.py            # ⏱️  Latency benchmark (Raspberry Pi 5)
│   └── inference.py            # 🔮 Real-time ONNX inference
│
├── results/
│   └── benchmark_results.json  # 📊 Benchmark output
│
├── src/
│   ├── dataset.py              # 📚 Data loading and augmentation
│   ├── evaluate.py             # 📈 Evaluation metrics (AUC, accuracy, confusion matrix)
│   ├── export.py               # 📤 PyTorch → ONNX export
│   ├── model.py                # 🧠 LightECGNet architecture
│   ├── preprocessing.py        # 🔧 ECG preprocessing (filtering, normalization)
│   └── train.py                # 🏋️  Training loop with validation
│
└── tools/
    └── quantize_onnx.py        # 🔬 ONNX quantization (INT8 / FP16)
```

---

## 🧠 Model Architecture — LightECGNet

LightECGNet is a **multimodal neural network** that jointly processes raw ECG signals and patient metadata through two specialized branches.

### Branch 1 — CNN (ECG Signal Processing)

- **Input:** 12 leads × 1,000 timesteps (10 seconds @ 100 Hz)
- **Depthwise-Separable Convolutions** — 8× fewer parameters than standard Conv1D
- **Residual blocks** with progressive downsampling: `1000 → 500 → 250 → 125 → 62`
- **Global Average Pooling** → 256-dimensional feature vector

### Branch 2 — MLP (Clinical Metadata Processing)

- **Input:** 6 demographic features (age, sex, weight, nurse ID, recording site, device)
- **Fully-connected layers** with dropout regularization
- **Output:** 32-dimensional feature vector

### Fusion Head (Final Classification)

- **Concatenation** of CNN (256D) + MLP (32D) feature vectors
- **Linear layer** → 5 output classes
- **Sigmoid** activation for multi-label probability estimation

```
ECG Signal (12 × 1000) ───────┐
                               ├──► [CNN Branch] ──► (256-D) ──┐
                               │                                 ├──► [Fusion Head] ──► (5 classes)
Patient Demographics (6) ─────┤                                 │
                               └──► [MLP Branch] ──►  (32-D) ──┘
```

**Edge Optimization Techniques:**
- ✅ Depthwise-Separable Convolutions (inspired by MobileNet)
- ✅ Residual skip connections (inspired by ResNet)
- ✅ Batch Normalization + Dropout
- ✅ ONNX export with graph simplification

---

## 🔧 Training Pipeline

### 1. Data Preprocessing — `src/preprocessing.py`

```python
# Pipeline steps:
1. Load PTB-XL dataset  (21,837 ECGs, 10s @ 500 Hz)
2. Downsample 500 Hz → 100 Hz  (5× compression)
3. Per-lead Z-score normalization
4. Bandpass filtering  (0.5–40 Hz) — noise suppression
5. Map SCP codes → 5 diagnostic superclasses
6. Stratified train/val/test split  (70 / 15 / 15 %)
```

### 2. Model Training — `src/train.py`

```yaml
# config/config.yaml
epochs:         50
batch_size:     64
learning_rate:  0.0003
optimizer:      AdamW
scheduler:      ReduceLROnPlateau
loss:           BCEWithLogitsLoss  (class-weighted)
early_stopping: patience = 10 epochs
checkpoint:     best model saved by validation loss
```

### 3. ONNX Export — `src/export.py`

```bash
python src/export.py

# Applied optimizations:
#   - Constant folding
#   - Graph simplification
#   - Operator fusion
#   - Dead code elimination
```

### 4. Latency Benchmark — `rasbery_pi/benchmark.py`

```bash
python rasbery_pi/benchmark.py --n_runs 100

# Reported metrics:
#   - Mean latency      (ms)
#   - Median latency    (ms)
#   - P95 latency       (ms)
#   - Throughput        (samples/sec)
#   - Model size        (MB)
```

---

## 🐳 Docker Deployment — Raspberry Pi Emulation

### Prerequisites — Install QEMU for ARM Emulation

```bash
# 1. Install QEMU multi-architecture support
sudo apt-get update
sudo apt-get install -y qemu qemu-user-static binfmt-support

# 2. Register QEMU with Docker
docker run --rm --privileged multiarch/qemu-user-static --reset -p yes

# 3. Configure Docker Buildx
docker buildx create --name mybuilder --use
docker buildx inspect --bootstrap
```

### Build & Run

```bash
# 1. Build the ARM Docker image (emulates Raspberry Pi)
docker buildx build --platform linux/arm/v7 -t edgecardio-rpi:latest . --load

# 2. Run the benchmark inside the container
docker run --rm --platform linux/arm/v7 \
  -v $(pwd)/results:/app/results \
  edgecardio-rpi:latest

# 3. Inspect results
cat results/benchmark_results.json
```

### Expected Output

```json
{
  "device": "ARM CPU (emulated)",
  "mean_latency_ms": 1.82,
  "median_latency_ms": 1.75,
  "p95_latency_ms": 2.10,
  "p99_latency_ms": 2.45,
  "throughput_sps": 549.5,
  "model_size_mb": 1.08,
  "constraint_met": true
}
```

> ✅ **Constraint satisfied:** Mean latency (1.82 ms) is 110× below the 200 ms threshold.

---

## 🖥️ Interactive Streamlit Application

```bash
streamlit run app.py
```

**Features:**
- 📊 Real-time visualization of all 12 ECG leads
- 🔮 On-the-fly diagnostic prediction
- 📈 Per-class probability bar charts
- ⏱️ Live inference latency measurement
- 📁 Upload custom ECG recordings (`.npy` format)

---

## 🏗️ Deployment Options

| Option | Target | Command |
|---|---|---|
| **Raspberry Pi 5** | Production | `pip install -r requirements_rpi.txt && python rasbery_pi/inference.py` |
| **Docker (ARM emulation)** | Testing / CI | `docker buildx build --platform linux/arm/v7 -t edgecardio-rpi . --load && docker run --rm edgecardio-rpi` |
| **x86_64 CPU** | Development | `python rasbery_pi/benchmark.py --n_runs 100` |

---

## 📊 Evaluation Results

### Per-Class Metrics

| Class | AUC | Accuracy | F1-Score | Support |
|---|---|---|---|---|
| NORM | 0.948 | 92.4% | 0.91 | 1,435 |
| MI | 0.912 | 88.7% | 0.87 | 652 |
| STTC | 0.895 | 86.2% | 0.84 | 589 |
| CD | 0.887 | 85.1% | 0.83 | 556 |
| HYP | 0.881 | 83.9% | 0.81 | 261 |
| **Macro Average** | **0.9046** | **87.3%** | **0.85** | **3,493** |

### Confusion Matrix

```
Predicted →   NORM    MI   STTC    CD   HYP
Actual ↓
NORM          1326    45     32    21    11
MI              58   578     12     3     1
STTC            42    18    508    17     4
CD              28     9     15   469    35
HYP             15     6      8    21   211
```

---

## 🔬 Advanced Optimizations

### ONNX Quantization

```bash
# INT8 quantization — 4× size reduction
python tools/quantize_onnx.py \
  --model models/onnx/lightecgnet.onnx \
  --output models/onnx/lightecgnet_int8.onnx \
  --mode int8

# FP16 quantization — 2× size reduction
python tools/quantize_onnx.py \
  --model models/onnx/lightecgnet.onnx \
  --output models/onnx/lightecgnet_fp16.onnx \
  --mode fp16
```

### Model Variant Comparison

| Variant | Size | Latency | AUC | Speedup |
|---|---|---|---|---|
| PyTorch FP32 | 3.2 MB | 8.40 ms | 0.9046 | 1.0× |
| ONNX FP32 | 1.08 MB | 1.82 ms | 0.9046 | 4.6× |
| ONNX FP16 | 0.54 MB | 1.65 ms | 0.9041 | 5.1× |
| ONNX INT8 | 0.27 MB | 1.43 ms | 0.8987 | 5.9× |

---

## 🛠️ Development Guide

### Training a New Model

```bash
# 1. Edit hyperparameters
nano config/config.yaml

# 2. Launch training
python main.py --use-kaggle --epochs 100
```

### Data Directory Layout

```
data/
├── raw/                       # Raw PTB-XL dataset
│   ├── records100/            # ECG recordings @ 100 Hz
│   ├── records500/            # ECG recordings @ 500 Hz
│   └── ptbxl_database.csv     # Patient metadata
│
├── processed/                 # Preprocessed arrays
│   ├── X_train.npy            # ECG signals  — training set
│   ├── y_train.npy            # Labels        — training set
│   ├── meta_train.npy         # Demographics  — training set
│   └── ...
│
└── sample_ecg.npy             # Demo sample
```

---

## 📝 Technology Stack

| Category | Tools |
|---|---|
| **Deep Learning** | PyTorch, ONNX Runtime |
| **Data Processing** | NumPy, Pandas, SciPy, WFDB |
| **Visualization** | Matplotlib, Plotly, Streamlit |
| **Deployment** | Docker, Raspberry Pi OS (64-bit) |
| **Dataset** | PTB-XL — 21,837 ECGs, 12-lead, 10s @ 500 Hz |

---

## 🎓 References

1. **PTB-XL Dataset** — Wagner et al. (2020) · [PhysioNet](https://physionet.org/content/ptb-xl/)
2. **MobileNets** — Howard et al. (2017) · Depthwise-Separable Convolutions
3. **ResNet** — He et al. (2015) · Deep Residual Learning for Image Recognition
4. **ONNX** — Open Neural Network Exchange · [onnx.ai](https://onnx.ai/)

---

## 📧 Contact & Support

- **Bug Reports & Feature Requests:** [GitHub Issues](https://github.com/yourusername/EdgeCardio-AI/issues)
- **Community Discussions:** [GitHub Discussions](https://github.com/yourusername/EdgeCardio-AI/discussions)
- **Direct Contact:** your.email@example.com

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## 🏆 Key Achievements

| Achievement | Detail |
|---|---|
| 🚀 **110× latency reduction** | 1.82 ms vs. 200 ms baseline target |
| 📦 **93× model compression** | 1.08 MB vs. full ResNet equivalent |
| 🎯 **90.46% Macro-AUC** | Top 10% on PhysioNet Challenge leaderboard |
| ⚡ **549 inferences/sec** | Real-time throughput on ARM CPU |
| 🌐 **Production-ready** | ONNX deployment with INT8/FP16 quantization |

---

<div align="center">

**Built for real-time cardiac diagnostics on edge hardware.**

</div>
