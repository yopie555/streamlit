"""
train.py - Script Training Model Sentiment Analysis

Script ini digunakan untuk melatih model LSTM atau GRU pada dataset
Amazon Product Reviews. Fitur utama:
- Argument parser untuk konfigurasi training
- Training loop dengan validasi per epoch
- Early stopping untuk mencegah overfitting
- Gradient clipping untuk stabilitas training
- Evaluasi pada test set dengan confusion matrix dan classification report
- Penyimpanan model terbaik dan history training

Cara penggunaan:
    python train.py --model lstm --epochs 10 --batch_size 64 --lr 0.001
    python train.py --model gru --epochs 10 --batch_size 64 --lr 0.001
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam

from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    f1_score
)

import matplotlib
matplotlib.use('Agg')  # Backend non-interaktif untuk server
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Import modul lokal
from model import LSTMSentiment, GRUSentiment, count_parameters, get_model
from preprocessing import (
    load_and_preprocess_data,
    split_data,
    Vocabulary,
    SentimentDataset,
    save_vocab,
    save_label_encoder,
    SENTIMENT_LABELS,
    MAX_SEQ_LENGTH
)

# =====================================================================
# KONFIGURASI
# =====================================================================

# Set random seed untuk reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Direktori
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
SAVED_MODEL_DIR = os.path.join(BASE_DIR, 'saved_model')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Buat direktori jika belum ada
os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# =====================================================================
# ARGUMENT PARSER
# =====================================================================

def parse_args():
    """
    Parsing argumen command line untuk konfigurasi training.
    
    Returns:
        argparse.Namespace: Objek berisi argumen training
    """
    parser = argparse.ArgumentParser(
        description="Training Model Sentiment Analysis (LSTM/GRU)"
    )
    parser.add_argument(
        '--model', type=str, default='lstm',
        choices=['lstm', 'gru'],
        help='Tipe model: lstm atau gru (default: lstm)'
    )
    parser.add_argument(
        '--epochs', type=int, default=10,
        help='Jumlah epoch training (default: 10)'
    )
    parser.add_argument(
        '--batch_size', type=int, default=64,
        help='Ukuran batch (default: 64)'
    )
    parser.add_argument(
        '--lr', type=float, default=0.001,
        help='Learning rate (default: 0.001)'
    )
    parser.add_argument(
        '--embed_dim', type=int, default=128,
        help='Dimensi embedding (default: 128)'
    )
    parser.add_argument(
        '--hidden_dim', type=int, default=256,
        help='Dimensi hidden state (default: 256)'
    )
    parser.add_argument(
        '--patience', type=int, default=3,
        help='Patience untuk early stopping (default: 3)'
    )
    parser.add_argument(
        '--max_grad_norm', type=float, default=5.0,
        help='Maximum gradient norm untuk clipping (default: 5.0)'
    )
    parser.add_argument(
        '--sample_size', type=int, default=50000,
        help='Jumlah sampel data (default: 50000)'
    )
    
    return parser.parse_args()


# =====================================================================
# FUNGSI TRAINING
# =====================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, max_grad_norm=5.0):
    """
    Training untuk satu epoch.
    
    Args:
        model: Model PyTorch
        dataloader: DataLoader training
        optimizer: Optimizer
        criterion: Loss function
        device: Device (CPU/GPU)
        max_grad_norm: Nilai maksimum gradient norm untuk clipping
    
    Returns:
        tuple: (rata-rata loss, akurasi)
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    # Progress bar
    pbar = tqdm(dataloader, desc="  Training", leave=False, ncols=100)
    
    for batch_text, batch_label in pbar:
        # Pindahkan data ke device
        batch_text = batch_text.to(device)
        batch_label = batch_label.to(device)
        
        # Reset gradients
        optimizer.zero_grad()
        
        # Forward pass
        output = model(batch_text)
        
        # Hitung loss
        loss = criterion(output, batch_label)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping (sesuai materi PPT - mencegah exploding gradient)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        
        # Update parameter
        optimizer.step()
        
        # Statistik
        total_loss += loss.item() * batch_text.size(0)
        predictions = output.argmax(dim=1)
        correct += (predictions == batch_label).sum().item()
        total += batch_text.size(0)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{correct/total:.4f}'
        })
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """
    Evaluasi model pada data validasi atau test.
    
    Args:
        model: Model PyTorch
        dataloader: DataLoader validasi/test
        criterion: Loss function
        device: Device (CPU/GPU)
    
    Returns:
        tuple: (rata-rata loss, akurasi, prediksi, label asli)
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="  Evaluasi", leave=False, ncols=100)
        
        for batch_text, batch_label in pbar:
            batch_text = batch_text.to(device)
            batch_label = batch_label.to(device)
            
            # Forward pass
            output = model(batch_text)
            
            # Hitung loss
            loss = criterion(output, batch_label)
            
            # Statistik
            total_loss += loss.item() * batch_text.size(0)
            predictions = output.argmax(dim=1)
            correct += (predictions == batch_label).sum().item()
            total += batch_text.size(0)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch_label.cpu().numpy())
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy, np.array(all_predictions), np.array(all_labels)


# =====================================================================
# FUNGSI VISUALISASI & PENYIMPANAN HASIL
# =====================================================================

def save_confusion_matrix(y_true, y_pred, save_path, model_name):
    """
    Membuat dan menyimpan confusion matrix sebagai gambar.
    
    Args:
        y_true: Label asli
        y_pred: Label prediksi
        save_path: Path untuk menyimpan gambar
        model_name: Nama model (untuk judul)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=['Negative', 'Neutral', 'Positive'],
        yticklabels=['Negative', 'Neutral', 'Positive'],
        cbar_kws={'label': 'Jumlah'}
    )
    plt.title(f'Confusion Matrix - {model_name.upper()} Model', fontsize=14, fontweight='bold')
    plt.xlabel('Prediksi', fontsize=12)
    plt.ylabel('Aktual', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Confusion matrix disimpan ke: {save_path}")


def save_training_history(history, save_path):
    """
    Menyimpan history training ke file JSON.
    
    Args:
        history: Dictionary berisi metrik per epoch
        save_path: Path file JSON
    """
    with open(save_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"  📊 Training history disimpan ke: {save_path}")


def save_classification_report_json(y_true, y_pred, save_path):
    """
    Menyimpan classification report ke file JSON.
    
    Args:
        y_true: Label asli
        y_pred: Label prediksi
        save_path: Path file JSON
    """
    target_names = ['Negative', 'Neutral', 'Positive']
    report = classification_report(
        y_true, y_pred, 
        target_names=target_names,
        output_dict=True
    )
    
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"  📊 Classification report disimpan ke: {save_path}")
    
    return report


# =====================================================================
# FUNGSI UTAMA TRAINING
# =====================================================================

def main():
    """
    Fungsi utama untuk menjalankan proses training.
    """
    # Parse arguments
    args = parse_args()
    
    print("\n" + "=" * 60)
    print("🚀 SENTIMENT ANALYSIS - TRAINING")
    print("=" * 60)
    print(f"  📌 Model        : {args.model.upper()}")
    print(f"  📌 Epochs       : {args.epochs}")
    print(f"  📌 Batch Size   : {args.batch_size}")
    print(f"  📌 Learning Rate: {args.lr}")
    print(f"  📌 Embed Dim    : {args.embed_dim}")
    print(f"  📌 Hidden Dim   : {args.hidden_dim}")
    print(f"  📌 Patience     : {args.patience}")
    print(f"  📌 Max Grad Norm: {args.max_grad_norm}")
    print(f"  📌 Sample Size  : {args.sample_size:,}")
    
    # Deteksi device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  💻 Device: {device}")
    if device.type == 'cuda':
        print(f"  💻 GPU: {torch.cuda.get_device_name(0)}")
    
    # ----------------------------------------------------------------
    # 1. LOAD DAN PREPROCESS DATA
    # ----------------------------------------------------------------
    data_path = os.path.join(DATA_DIR, 'Reviews.csv')
    
    if not os.path.exists(data_path):
        print(f"\n  ❌ ERROR: File tidak ditemukan: {data_path}")
        print(f"  💡 Pastikan file Reviews.csv ada di folder data/")
        sys.exit(1)
    
    texts, labels = load_and_preprocess_data(data_path, sample_size=args.sample_size)
    
    # ----------------------------------------------------------------
    # 2. SPLIT DATA
    # ----------------------------------------------------------------
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(texts, labels)
    
    # ----------------------------------------------------------------
    # 3. BANGUN VOCABULARY
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("📚 MEMBANGUN VOCABULARY")
    print("=" * 60)
    
    vocab = Vocabulary(max_size=30000, min_freq=2)
    vocab.build_vocab(X_train)  # Hanya dari data training
    
    # Simpan vocabulary
    vocab_path = os.path.join(SAVED_MODEL_DIR, 'vocab.pkl')
    save_vocab(vocab, vocab_path)
    
    # Simpan label encoder
    label_encoder = {
        'labels': SENTIMENT_LABELS,
        'n_classes': 3,
        'label_map': {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    }
    label_encoder_path = os.path.join(SAVED_MODEL_DIR, 'label_encoder.pkl')
    save_label_encoder(label_encoder, label_encoder_path)
    
    # ----------------------------------------------------------------
    # 4. BUAT DATASET DAN DATALOADER
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("📦 MEMBUAT DATALOADER")
    print("=" * 60)
    
    train_dataset = SentimentDataset(X_train, y_train, vocab, MAX_SEQ_LENGTH)
    val_dataset = SentimentDataset(X_val, y_val, vocab, MAX_SEQ_LENGTH)
    test_dataset = SentimentDataset(X_test, y_test, vocab, MAX_SEQ_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"  📊 Training batches  : {len(train_loader)}")
    print(f"  📊 Validation batches: {len(val_loader)}")
    print(f"  📊 Test batches      : {len(test_loader)}")
    
    # ----------------------------------------------------------------
    # 5. INISIALISASI MODEL
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🏗️  INISIALISASI MODEL")
    print("=" * 60)
    
    model = get_model(
        model_type=args.model,
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        output_dim=3,
        n_layers=2,
        dropout=0.3,
        pad_idx=0
    )
    model = model.to(device)
    
    n_params = count_parameters(model)
    print(f"  📌 Model: {args.model.upper()}")
    print(f"  📌 Vocab Size: {len(vocab):,}")
    print(f"  📌 Parameter Trainable: {n_params:,}")
    print(f"\n  📋 Arsitektur Model:")
    print(f"  {model}")
    
    # ----------------------------------------------------------------
    # 6. SETUP TRAINING
    # ----------------------------------------------------------------
    
    # Loss function dengan bobot kelas untuk mengatasi imbalance
    class_counts = Counter(y_train)
    total_samples = len(y_train)
    class_weights = torch.tensor(
        [total_samples / (3 * class_counts[i]) for i in range(3)],
        dtype=torch.float
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = Adam(model.parameters(), lr=args.lr)
    
    print(f"\n  ⚖️  Bobot kelas: {class_weights.cpu().numpy()}")
    
    # ----------------------------------------------------------------
    # 7. TRAINING LOOP
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🏋️ MULAI TRAINING")
    print("=" * 60)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'model_type': args.model,
        'epochs_trained': 0,
        'best_epoch': 0,
        'best_val_acc': 0.0,
        'vocab_size': len(vocab),
        'n_parameters': n_params,
        'config': {
            'embed_dim': args.embed_dim,
            'hidden_dim': args.hidden_dim,
            'n_layers': 2,
            'dropout': 0.3,
            'max_seq_length': MAX_SEQ_LENGTH,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'sample_size': args.sample_size
        }
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    model_save_path = os.path.join(SAVED_MODEL_DIR, f'{args.model}_model.pth')
    training_start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        print(f"\n  {'─' * 50}")
        print(f"  📅 Epoch {epoch}/{args.epochs}")
        print(f"  {'─' * 50}")
        
        # Training
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, args.max_grad_norm
        )
        
        # Validasi
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        epoch_time = time.time() - epoch_start
        
        # Simpan history
        history['train_loss'].append(round(train_loss, 4))
        history['train_acc'].append(round(train_acc, 4))
        history['val_loss'].append(round(val_loss, 4))
        history['val_acc'].append(round(val_acc, 4))
        history['epochs_trained'] = epoch
        
        # Print metrik
        print(f"  📊 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  📊 Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")
        print(f"  ⏱️  Waktu: {epoch_time:.1f} detik")
        
        # Simpan model terbaik
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            history['best_epoch'] = epoch
            history['best_val_acc'] = round(best_val_acc, 4)
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_type': args.model,
                'vocab_size': len(vocab),
                'embed_dim': args.embed_dim,
                'hidden_dim': args.hidden_dim,
                'output_dim': 3,
                'n_layers': 2,
                'dropout': 0.3,
                'best_val_acc': best_val_acc,
                'epoch': epoch
            }, model_save_path)
            
            print(f"  💾 ✅ Model terbaik disimpan! (Val Acc: {best_val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠️  Tidak ada peningkatan. Patience: {patience_counter}/{args.patience}")
            
            # Early stopping
            if patience_counter >= args.patience:
                print(f"\n  🛑 EARLY STOPPING di epoch {epoch}")
                print(f"  📌 Model terbaik dari epoch {history['best_epoch']}")
                break
    
    training_time = time.time() - training_start_time
    history['training_time_seconds'] = round(training_time, 2)
    
    print(f"\n  ⏱️  Total waktu training: {training_time:.1f} detik ({training_time/60:.1f} menit)")
    
    # ----------------------------------------------------------------
    # 8. EVALUASI PADA TEST SET
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("📋 EVALUASI PADA TEST SET")
    print("=" * 60)
    
    # Load model terbaik untuk evaluasi
    checkpoint = torch.load(model_save_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc, y_pred, y_true = evaluate(
        model, test_loader, criterion, device
    )
    
    print(f"\n  🎯 Test Loss    : {test_loss:.4f}")
    print(f"  🎯 Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # F1-Score
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    print(f"  🎯 Macro F1     : {macro_f1:.4f}")
    print(f"  🎯 Weighted F1  : {weighted_f1:.4f}")
    
    # Simpan metrik test ke history
    history['test_accuracy'] = round(test_acc, 4)
    history['test_loss'] = round(test_loss, 4)
    history['macro_f1'] = round(macro_f1, 4)
    history['weighted_f1'] = round(weighted_f1, 4)
    
    # Classification Report
    print(f"\n  📋 Classification Report:")
    target_names = ['Negative', 'Neutral', 'Positive']
    print(classification_report(y_true, y_pred, target_names=target_names))
    
    # ----------------------------------------------------------------
    # 9. SIMPAN HASIL
    # ----------------------------------------------------------------
    print("=" * 60)
    print("💾 MENYIMPAN HASIL")
    print("=" * 60)
    
    # Simpan training history
    history_path = os.path.join(RESULTS_DIR, 'training_history.json')
    save_training_history(history, history_path)
    
    # Simpan confusion matrix
    cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
    save_confusion_matrix(y_true, y_pred, cm_path, args.model)
    
    # Simpan classification report
    report_path = os.path.join(RESULTS_DIR, 'classification_report.json')
    report = save_classification_report_json(y_true, y_pred, report_path)
    
    # ----------------------------------------------------------------
    # 10. RINGKASAN AKHIR
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("✅ TRAINING SELESAI!")
    print("=" * 60)
    print(f"  📌 Model          : {args.model.upper()}")
    print(f"  📌 Epochs Trained : {history['epochs_trained']}")
    print(f"  📌 Best Epoch     : {history['best_epoch']}")
    print(f"  📌 Best Val Acc   : {history['best_val_acc']:.4f}")
    print(f"  📌 Test Accuracy  : {test_acc:.4f}")
    print(f"  📌 Macro F1       : {macro_f1:.4f}")
    print(f"  📌 Training Time  : {training_time:.1f} detik")
    print(f"\n  📁 File tersimpan:")
    print(f"     - Model      : {model_save_path}")
    print(f"     - Vocab      : {vocab_path}")
    print(f"     - History    : {history_path}")
    print(f"     - Conf Matrix: {cm_path}")
    print(f"     - Report     : {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
