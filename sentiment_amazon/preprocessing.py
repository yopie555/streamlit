"""
preprocessing.py - Modul Preprocessing Teks untuk Sentiment Analysis

File ini berisi fungsi-fungsi untuk:
- Membersihkan teks ulasan (remove HTML, URL, karakter spesial)
- Membangun vocabulary dari data training
- Mengkonversi teks menjadi sekuens angka
- Padding/truncating sekuens ke panjang tetap
- Split data menjadi train/val/test
- Menyimpan dan memuat vocabulary & label encoder
"""

import re
import os
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset

# Set random seed untuk reproducibility
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# KONSTANTA
# =====================================================================

# Token khusus
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

# Parameter default
MAX_VOCAB_SIZE = 30000
MIN_WORD_FREQ = 2
MAX_SEQ_LENGTH = 200
SAMPLE_SIZE = 50000

# Label sentimen
SENTIMENT_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
SENTIMENT_EMOJIS = {0: "😡", 1: "😐", 2: "😊"}


# =====================================================================
# FUNGSI PEMBERSIHAN TEKS
# =====================================================================

def clean_text(text):
    """
    Membersihkan teks ulasan dari noise.
    
    Langkah-langkah:
    1. Lowercase semua karakter
    2. Hapus HTML tags (sering muncul di Amazon reviews)
    3. Hapus URL
    4. Hapus karakter spesial dan angka
    5. Hapus extra whitespace
    
    Args:
        text (str): Teks ulasan mentah
    
    Returns:
        str: Teks yang sudah dibersihkan
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Hapus HTML tags (misalnya <br />, <p>, dll)
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # 3. Hapus URL
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # 4. Hapus karakter spesial dan angka, sisakan huruf dan spasi
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # 5. Hapus extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def tokenize(text):
    """
    Tokenisasi teks menjadi list kata menggunakan split().
    
    Args:
        text (str): Teks yang sudah dibersihkan
    
    Returns:
        list: List token/kata
    """
    return text.split()


# =====================================================================
# KONVERSI SCORE KE LABEL SENTIMEN
# =====================================================================

def score_to_sentiment(score):
    """
    Mengkonversi score rating (1-5) menjadi label sentimen (0-2).
    
    Mapping:
        Score 1-2 → Negative (0)
        Score 3   → Neutral  (1)
        Score 4-5 → Positive (2)
    
    Args:
        score (int): Rating produk (1-5)
    
    Returns:
        int: Label sentimen (0, 1, atau 2)
    """
    if score <= 2:
        return 0  # Negative
    elif score == 3:
        return 1  # Neutral
    else:
        return 2  # Positive


# =====================================================================
# KELAS VOCABULARY
# =====================================================================

class Vocabulary:
    """
    Kelas untuk membangun dan mengelola vocabulary.
    
    Vocabulary memetakan kata ke index numerik dan sebaliknya.
    Menggunakan token khusus <PAD> (index 0) dan <UNK> (index 1).
    
    Args:
        max_size (int): Ukuran maksimum vocabulary
        min_freq (int): Frekuensi minimum kata untuk dimasukkan ke vocabulary
    """
    
    def __init__(self, max_size=MAX_VOCAB_SIZE, min_freq=MIN_WORD_FREQ):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2word = {PAD_IDX: PAD_TOKEN, UNK_IDX: UNK_TOKEN}
        self.word_count = Counter()
        self.n_words = 2  # Mulai dari 2 karena sudah ada PAD dan UNK
    
    def build_vocab(self, texts):
        """
        Membangun vocabulary dari kumpulan teks.
        
        Args:
            texts (list): List teks yang sudah di-tokenisasi
        """
        # Hitung frekuensi setiap kata
        for text in texts:
            tokens = tokenize(text)
            self.word_count.update(tokens)
        
        # Ambil kata-kata yang memenuhi minimum frekuensi
        # Urutkan berdasarkan frekuensi (paling sering dulu)
        valid_words = [
            word for word, count in self.word_count.most_common()
            if count >= self.min_freq
        ]
        
        # Batasi ukuran vocabulary (kurangi 2 untuk PAD dan UNK)
        valid_words = valid_words[:self.max_size - 2]
        
        # Tambahkan kata ke vocabulary
        for word in valid_words:
            self.word2idx[word] = self.n_words
            self.idx2word[self.n_words] = word
            self.n_words += 1
        
        print(f"  📚 Vocabulary berhasil dibangun!")
        print(f"  📊 Total kata unik: {len(self.word_count)}")
        print(f"  📊 Kata dalam vocab (freq >= {self.min_freq}): {self.n_words}")
    
    def text_to_indices(self, text):
        """
        Mengkonversi teks menjadi list index berdasarkan vocabulary.
        
        Args:
            text (str): Teks yang sudah dibersihkan
        
        Returns:
            list: List index kata
        """
        tokens = tokenize(text)
        return [self.word2idx.get(token, UNK_IDX) for token in tokens]
    
    def __len__(self):
        return self.n_words


# =====================================================================
# DATASET CLASS PYTORCH
# =====================================================================

class SentimentDataset(Dataset):
    """
    PyTorch Dataset untuk data sentimen.
    
    Args:
        texts (list): List teks yang sudah dibersihkan
        labels (list): List label sentimen
        vocab (Vocabulary): Objek vocabulary untuk konversi teks ke index
        max_length (int): Panjang maksimum sekuens
    """
    
    def __init__(self, texts, labels, vocab, max_length=MAX_SEQ_LENGTH):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        """
        Mengambil satu sampel data.
        
        Returns:
            tuple: (tensor teks yang sudah dipadding, tensor label)
        """
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Konversi teks ke index
        indices = self.vocab.text_to_indices(text)
        
        # Padding atau truncating ke max_length
        if len(indices) >= self.max_length:
            # Truncate: ambil max_length token pertama
            indices = indices[:self.max_length]
        else:
            # Padding: tambahkan PAD_IDX di belakang
            indices = indices + [PAD_IDX] * (self.max_length - len(indices))
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)


# =====================================================================
# FUNGSI LOAD & PREPROCESS DATA
# =====================================================================

def load_and_preprocess_data(data_path, sample_size=SAMPLE_SIZE):
    """
    Memuat dan mempreproses dataset Amazon Reviews.
    
    Langkah-langkah:
    1. Load CSV
    2. Ambil kolom 'Text' dan 'Score'
    3. Hapus baris dengan nilai kosong
    4. Konversi Score ke label sentimen
    5. Stratified sampling untuk mengambil subset data
    6. Bersihkan teks
    
    Args:
        data_path (str): Path ke file Reviews.csv
        sample_size (int): Jumlah sampel yang diambil
    
    Returns:
        tuple: (texts, labels) - list teks bersih dan list label
    """
    print("=" * 60)
    print("📂 MEMUAT DATASET")
    print("=" * 60)
    
    # Load CSV
    print(f"  📖 Membaca file: {data_path}")
    df = pd.read_csv(data_path)
    print(f"  📊 Total baris dalam dataset: {len(df):,}")
    
    # Ambil kolom yang diperlukan
    df = df[['Text', 'Score']].copy()
    
    # Hapus baris dengan nilai kosong
    df.dropna(subset=['Text', 'Score'], inplace=True)
    print(f"  📊 Baris setelah hapus NA: {len(df):,}")
    
    # Konversi Score ke label sentimen
    df['sentiment'] = df['Score'].apply(score_to_sentiment)
    
    # Tampilkan distribusi sebelum sampling
    print(f"\n  📊 Distribusi sentimen (sebelum sampling):")
    dist = df['sentiment'].value_counts().sort_index()
    for label, count in dist.items():
        print(f"     {SENTIMENT_LABELS[label]}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Stratified sampling
    if sample_size and sample_size < len(df):
        print(f"\n  🎯 Melakukan stratified sampling: {sample_size:,} sampel")
        df_sampled, _ = train_test_split(
            df, 
            train_size=sample_size, 
            stratify=df['sentiment'],
            random_state=42
        )
        df = df_sampled.reset_index(drop=True)
    
    # Tampilkan distribusi setelah sampling
    print(f"\n  📊 Distribusi sentimen (setelah sampling):")
    dist = df['sentiment'].value_counts().sort_index()
    for label, count in dist.items():
        print(f"     {SENTIMENT_LABELS[label]}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Bersihkan teks
    print(f"\n  🧹 Membersihkan teks...")
    df['clean_text'] = df['Text'].apply(clean_text)
    
    # Hapus teks kosong setelah cleaning
    df = df[df['clean_text'].str.len() > 0].reset_index(drop=True)
    print(f"  ✅ Teks berhasil dibersihkan. Total data: {len(df):,}")
    
    texts = df['clean_text'].tolist()
    labels = df['sentiment'].tolist()
    
    return texts, labels


def split_data(texts, labels, test_size=0.15, val_size=0.15):
    """
    Membagi data menjadi train, validation, dan test set.
    
    Split ratio: 70% train, 15% validation, 15% test
    
    Args:
        texts (list): List teks
        labels (list): List label
        test_size (float): Proporsi data test
        val_size (float): Proporsi data validation
    
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    print("\n" + "=" * 60)
    print("✂️  MEMBAGI DATA (70/15/15)")
    print("=" * 60)
    
    # Split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels,
        test_size=test_size,
        stratify=labels,
        random_state=42
    )
    
    # Split train+val menjadi train vs val
    # val_size relatif terhadap sisa data
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        stratify=y_temp,
        random_state=42
    )
    
    print(f"  📊 Training set  : {len(X_train):,} sampel")
    print(f"  📊 Validation set: {len(X_val):,} sampel")
    print(f"  📊 Test set      : {len(X_test):,} sampel")
    
    # Tampilkan distribusi per split
    for name, labels_split in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        dist = Counter(labels_split)
        total = len(labels_split)
        print(f"\n  📊 Distribusi {name}:")
        for label in sorted(dist.keys()):
            print(f"     {SENTIMENT_LABELS[label]}: {dist[label]:,} ({dist[label]/total*100:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


# =====================================================================
# FUNGSI SIMPAN & MUAT
# =====================================================================

def save_vocab(vocab, path):
    """
    Menyimpan objek Vocabulary ke file pickle.
    
    Args:
        vocab (Vocabulary): Objek vocabulary
        path (str): Path file untuk menyimpan
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(vocab, f)
    print(f"  💾 Vocabulary disimpan ke: {path}")


def load_vocab(path):
    """
    Memuat objek Vocabulary dari file pickle.
    
    Args:
        path (str): Path file vocabulary
    
    Returns:
        Vocabulary: Objek vocabulary yang dimuat
    
    Raises:
        FileNotFoundError: Jika file tidak ditemukan
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File vocabulary tidak ditemukan: {path}")
    
    with open(path, 'rb') as f:
        vocab = pickle.load(f)
    return vocab


def save_label_encoder(encoder_info, path):
    """
    Menyimpan informasi label encoder ke file pickle.
    
    Args:
        encoder_info (dict): Dictionary berisi mapping label
        path (str): Path file untuk menyimpan
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(encoder_info, f)
    print(f"  💾 Label encoder disimpan ke: {path}")


def load_label_encoder(path):
    """
    Memuat informasi label encoder dari file pickle.
    
    Args:
        path (str): Path file label encoder
    
    Returns:
        dict: Dictionary berisi mapping label
    
    Raises:
        FileNotFoundError: Jika file tidak ditemukan
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File label encoder tidak ditemukan: {path}")
    
    with open(path, 'rb') as f:
        encoder_info = pickle.load(f)
    return encoder_info


# =====================================================================
# FUNGSI PREDIKSI UNTUK SATU TEKS
# =====================================================================

def preprocess_single_text(text, vocab, max_length=MAX_SEQ_LENGTH):
    """
    Mempreproses satu teks untuk prediksi.
    
    Args:
        text (str): Teks ulasan mentah
        vocab (Vocabulary): Objek vocabulary
        max_length (int): Panjang maksimum sekuens
    
    Returns:
        torch.Tensor: Tensor teks yang sudah dipreproses, shape (1, max_length)
    """
    # Bersihkan teks
    cleaned = clean_text(text)
    
    # Konversi ke index
    indices = vocab.text_to_indices(cleaned)
    
    # Padding atau truncating
    if len(indices) >= max_length:
        indices = indices[:max_length]
    else:
        indices = indices + [PAD_IDX] * (max_length - len(indices))
    
    # Buat tensor dengan batch dimension
    tensor = torch.tensor([indices], dtype=torch.long)
    
    return tensor


if __name__ == "__main__":
    # Contoh penggunaan
    print("=" * 60)
    print("🧪 TEST PREPROCESSING")
    print("=" * 60)
    
    # Test cleaning
    sample_text = "<br />This is a GREAT product! I love it!!! Check http://example.com for more 😊"
    cleaned = clean_text(sample_text)
    print(f"\n  Original: {sample_text}")
    print(f"  Cleaned : {cleaned}")
    print(f"  Tokens  : {tokenize(cleaned)}")
    
    # Test score conversion
    print("\n  Score → Sentiment:")
    for score in range(1, 6):
        sentiment = score_to_sentiment(score)
        print(f"    Score {score} → {SENTIMENT_LABELS[sentiment]} ({sentiment})")
