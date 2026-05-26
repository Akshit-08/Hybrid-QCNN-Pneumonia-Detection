# ===========================
# Hybrid QCNN – Pneumonia Detection (PyTorch + Qiskit)
# ===========================

import os
import sys
import argparse
import random
import csv
import subprocess
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
from tqdm import tqdm
from collections import Counter
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.utils.tensorboard import SummaryWriter

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from skimage.metrics import peak_signal_noise_ratio

# GUI imports
try:
    import tkinter as tk
    from PIL import ImageTk
    _TK_AVAILABLE = True
except Exception:
    _TK_AVAILABLE = False

# Qiskit
try:
    from qiskit.utils import algorithm_globals
except Exception:
    class _AlgGlobalsShim:
        pass
    algorithm_globals = _AlgGlobalsShim()

from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

from qiskit_aer.primitives import Estimator as AerEstimator

# ===========================
# Dataset
# ===========================
class ChestXrayDataset(Dataset):
    def __init__(self, root_dir, split="train", img_size=8, augment=False):
        self.samples = []
        self.labels = []
        self.augment = augment

        base = os.path.join(root_dir, split)
        class_map = {"NORMAL": 0, "PNEUMONIA": 1}

        for cname, label in class_map.items():
            folder = os.path.join(base, cname)
            if not os.path.exists(folder):
                continue
            for fn in os.listdir(folder):
                if fn.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append(os.path.join(folder, fn))
                    self.labels.append(label)

        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10)
        ])

        self.transform = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = Image.open(self.samples[idx]).convert("RGB")
        if self.augment:
            img = self.aug(img)
        img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.float32), self.samples[idx]

# ===========================
# Classical Backbone
# ===========================
class SmallCNNBackbone(nn.Module):
    def __init__(self, latent_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, latent_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)

# ===========================
# Hybrid QCNN Model
# ===========================
class HybridQNNModel(nn.Module):
    def __init__(self, num_qubits, feature_dim):
        super().__init__()
        self.num_qubits = num_qubits

        # Classical backbone
        self.backbone = SmallCNNBackbone(latent_dim=feature_dim)

        # Projection: feature_dim → num_qubits (CRITICAL FIX)
        self.project = nn.Linear(feature_dim, num_qubits)

        # Quantum circuit
        feature_map = ZZFeatureMap(num_qubits)
        ansatz = RealAmplitudes(num_qubits)
        qc = QuantumCircuit(num_qubits)
        qc.compose(feature_map, inplace=True)
        qc.compose(ansatz, inplace=True)

        observable = SparsePauliOp.from_list(
            [("Z" + "I" * (num_qubits - 1), 1)]
        )

        qnn = EstimatorQNN(
            estimator=AerEstimator(),
            circuit=qc,
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            observables=observable
        )

        self.q_layer = TorchConnector(qnn)
        self.post = nn.Linear(1, 1)

    def forward(self, x):
        # Classical features
        f = self.backbone(x)            # shape: (B, feature_dim)

        # 🔥 THIS LINE FIXES YOUR ERROR
        f = torch.tanh(self.project(f)) # shape: (B, num_qubits)

        # Quantum layer
        q = self.q_layer(f)

        # Binary classifier
        return self.post(q).view(-1)

# ===========================
# Training / Evaluation
# ===========================
def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    preds, trues, losses = [], [], []

    for x, y, _ in tqdm(loader, leave=False):
        if train:
            optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        if train:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        preds += (torch.sigmoid(out) > 0.5).int().tolist()
        trues += y.int().tolist()

    acc = np.mean([p == t for p, t in zip(preds, trues)])
    return np.mean(losses), acc, preds, trues

# ===========================
# Metrics Computation
# ===========================
def compute_metrics(predictions, ground_truth):
    """Compute F1, Precision, Recall, Specificity, and ROC-AUC"""
    preds = np.array(predictions)
    trues = np.array(ground_truth)
    
    f1 = f1_score(trues, preds, zero_division=0)
    precision = precision_score(trues, preds, zero_division=0)
    recall = recall_score(trues, preds, zero_division=0)
    
    # Specificity (True Negative Rate)
    tn = np.sum((preds == 0) & (trues == 0))
    fp = np.sum((preds == 1) & (trues == 0))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # ROC-AUC (requires probabilities, approximate with binary predictions)
    try:
        auc = roc_auc_score(trues, preds)
    except:
        auc = 0.0
    
    return {
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'auc': auc
    }

def compute_psnr(img1, img2):
    """Compute PSNR between two images"""
    img1 = np.array(img1).astype(np.float32)
    img2 = np.array(img2).astype(np.float32)
    psnr = peak_signal_noise_ratio(img1, img2, data_range=255)
    return psnr

def save_detected_pneumonia_images(model, loader, save_dir, epoch):
    """Save images with pneumonia detected (prediction = 1)"""
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    saved_count = 0
    
    with torch.no_grad():
        for x, y, img_paths in tqdm(loader, desc="Saving pneumonia detections", leave=False):
            outputs = model(x)
            probs = torch.sigmoid(outputs).cpu().numpy()
            predictions = (probs > 0.5).astype(int)
            
            for idx, (img_path, pred, prob, true_label) in enumerate(
                zip(img_paths, predictions, probs, y.cpu().numpy())
            ):
                if pred == 1:  # Only save detected pneumonia cases
                    try:
                        img = Image.open(img_path).convert('RGB')
                        
                        # Add text overlay with prediction confidence
                        draw = ImageDraw.Draw(img)
                        text = f"PNEUMONIA DETECTED\nConfidence: {prob*100:.1f}%"
                        
                        # Add semi-transparent background for text
                        bbox = draw.textbbox((10, 10), text)
                        draw.rectangle(bbox, fill=(0, 0, 0, 200))
                        draw.text((10, 10), text, fill='red')
                        
                        # Save with descriptive name
                        filename = f"epoch{epoch:03d}_{os.path.basename(img_path).split('.')[0]}_conf{prob*100:.0f}.png"
                        save_path = os.path.join(save_dir, filename)
                        img.save(save_path)
                        saved_count += 1
                    except Exception as e:
                        print(f"Error saving {img_path}: {e}")
    
    return saved_count

# ===========================
# Main
# ===========================
def main(args):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    algorithm_globals.random_seed = 42

    # TensorBoard setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tb_log_dir = os.path.join(args.log_dir, f"pneumonia_detection_{timestamp}")
    writer = SummaryWriter(tb_log_dir)
    
    # Create directories for saving detected images
    detected_images_dir = os.path.join(args.save_detected_dir, f"detected_{timestamp}")
    
    print(f"📊 TensorBoard logs will be saved to: {tb_log_dir}")
    print(f"💾 Detected pneumonia images will be saved to: {detected_images_dir}")

    train_ds = ChestXrayDataset(args.data, "train", args.img_size, augment=True)
    val_ds   = ChestXrayDataset(args.data, "val", args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size)

    model = HybridQNNModel(args.num_qubits, args.feature_dim)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    labels = train_ds.labels
    pos_weight = torch.tensor([labels.count(0)/max(1, labels.count(1))])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_acc = 0.0
    best_f1 = 0.0
    
    for epoch in range(args.epochs):
        tr_loss, tr_acc, tr_preds, tr_trues = run_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc, vl_preds, vl_trues = run_epoch(model, val_loader, criterion)

        # Compute detailed metrics
        tr_metrics = compute_metrics(tr_preds, tr_trues)
        vl_metrics = compute_metrics(vl_preds, vl_trues)

        # Log to TensorBoard
        writer.add_scalar('Loss/Train', tr_loss, epoch)
        writer.add_scalar('Loss/Validation', vl_loss, epoch)
        
        writer.add_scalar('Accuracy/Train', tr_acc, epoch)
        writer.add_scalar('Accuracy/Validation', vl_acc, epoch)
        
        writer.add_scalar('F1_Score/Train', tr_metrics['f1'], epoch)
        writer.add_scalar('F1_Score/Validation', vl_metrics['f1'], epoch)
        
        writer.add_scalar('Precision/Train', tr_metrics['precision'], epoch)
        writer.add_scalar('Precision/Validation', vl_metrics['precision'], epoch)
        
        writer.add_scalar('Recall/Train', tr_metrics['recall'], epoch)
        writer.add_scalar('Recall/Validation', vl_metrics['recall'], epoch)
        
        writer.add_scalar('Specificity/Train', tr_metrics['specificity'], epoch)
        writer.add_scalar('Specificity/Validation', vl_metrics['specificity'], epoch)
        
        writer.add_scalar('ROC_AUC/Train', tr_metrics['auc'], epoch)
        writer.add_scalar('ROC_AUC/Validation', vl_metrics['auc'], epoch)
        
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Train - Loss: {tr_loss:.4f}, Acc: {tr_acc*100:.2f}%, F1: {tr_metrics['f1']:.4f}")
        print(f"  Val   - Loss: {vl_loss:.4f}, Acc: {vl_acc*100:.2f}%, F1: {vl_metrics['f1']:.4f}")
        print(f"  Metrics - Precision: {vl_metrics['precision']:.4f}, Recall: {vl_metrics['recall']:.4f}, Specificity: {vl_metrics['specificity']:.4f}")

        # Save model if best validation accuracy
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save(model.state_dict(), args.output_model)
            print(f"  ✅ Best model saved (Val Acc: {best_acc*100:.2f}%)")

        # Save detected pneumonia images at specified intervals
        if args.save_detected_images and (epoch + 1) % args.save_interval == 0:
            saved_count = save_detected_pneumonia_images(model, val_loader, detected_images_dir, epoch + 1)
            print(f"  📸 Saved {saved_count} detected pneumonia images")

    print("\n🎓 Training complete!")
    print(f"Best Val Acc: {best_acc*100:.2f}%")
    print(f"TensorBoard logs saved to: {tb_log_dir}")
    print(f"Run: tensorboard --logdir={args.log_dir}")
    
    writer.close()

# ===========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid QCNN Pneumonia Detection with TensorBoard Logging")
    parser.add_argument('--data', type=str, default='./chest_xray', help='Path to chest X-ray dataset')
    parser.add_argument('--img_size', type=int, default=8, help='Image size for model input')
    parser.add_argument('--num_qubits', type=int, default=4, help='Number of qubits in quantum circuit')
    parser.add_argument('--feature_dim', type=int, default=8, help='Feature dimension from CNN backbone')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--output_model', type=str, default='hybrid_qcnn_pneumonia.pt', help='Path to save best model')
    parser.add_argument('--log_dir', type=str, default='./runs', help='Directory to save TensorBoard logs')
    parser.add_argument('--save_detected_images', action='store_true', default=False, help='Save detected pneumonia images')
    parser.add_argument('--save_detected_dir', type=str, default='./detected_pneumonia', help='Directory to save detected images')
    parser.add_argument('--save_interval', type=int, default=5, help='Save detected images every N epochs')
    
    args = parser.parse_args()
    main(args)
