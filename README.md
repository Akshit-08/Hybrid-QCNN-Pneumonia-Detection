## Hybrid QCNN Pneumonia Detection

A Hybrid Quantum-Classical Deep Learning model for Pneumonia Detection using Chest X-ray images.

This project combines:

-  Classical CNN feature extraction using PyTorch
-  Quantum Neural Networks using Qiskit
-  TensorBoard visualization
-  Pneumonia detection image saving
-  Advanced evaluation metrics

The model uses a hybrid architecture where classical image features are projected into a quantum circuit for classification.

---

# Features

- Hybrid Quantum-Classical Neural Network
- Chest X-ray Pneumonia Detection
- Quantum Circuit using Qiskit
- TensorBoard Training Visualization
- Saves detected pneumonia images with confidence scores
- Metrics:
  - Accuracy
  - F1 Score
  - Precision
  - Recall
  - Specificity
  - ROC-AUC

---

# Tech Stack

- Python
- PyTorch
- Qiskit
- NumPy
- Scikit-learn
- TensorBoard
- PIL
- Torchvision

---

# Hybrid Architecture

Input X-ray Image
↓
Classical CNN Backbone
↓
Feature Projection Layer
↓
Quantum Neural Network (QNN)
↓
Binary Pneumonia Classification

---

# Dataset Structure

```bash
chest_xray/
│
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

---

# Installation

## 1) Clone Repository

```bash
git clone https://github.com/Akshit-08/Hybrid-QCNN-Pneumonia-Detection.git
cd Hybrid-QCNN-Pneumonia-Detection
```

---

## 2) Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3) Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 4) Run the Project

```bash
python main.py --data ./chest_xray --epochs 100 --batch_size 8
```

---

# TensorBoard

Run TensorBoard:

```bash
tensorboard --logdir=./runs
```

Open in browser:

```text
http://localhost:6006
```

---

# Save Detected Pneumonia Images

```bash
python main.py --save_detected_images
```

Detected images will be saved with confidence scores.

---

# Evaluation Metrics

The project computes:

- Accuracy
- F1 Score
- Precision
- Recall
- Specificity
- ROC-AUC

---

# Quantum Components

This project uses:

- ZZFeatureMap
- RealAmplitudes Ansatz
- EstimatorQNN
- TorchConnector

from Qiskit Machine Learning.

---

# Example Command

```bash
python main.py \
--data ./chest_xray \
--epochs 50 \
--batch_size 8 \
--num_qubits 4 \
--feature_dim 8
```

---

# Output Files

- Best trained model:
  - `hybrid_qcnn_pneumonia.pt`

- TensorBoard logs:
  - `./runs`

- Saved pneumonia detections:
  - `./detected_pneumonia`

---

# Future Improvements

- Real quantum hardware execution
- Better preprocessing pipeline
- Explainable AI visualization
- Web deployment
- Larger medical datasets

---

# Author

Developed using PyTorch + Qiskit for Hybrid Quantum Machine Learning research.

---

# License

This project is for educational and research purposes.
