# 🛒 Amazon Product Review Sentiment Analysis

Aplikasi analisis sentimen ulasan produk Amazon menggunakan arsitektur **LSTM** dan **GRU** (Recurrent Neural Network) dengan antarmuka web **Streamlit**.

---

## 📖 Deskripsi Proyek

Proyek ini merupakan implementasi sistem analisis sentimen yang dapat mengklasifikasikan ulasan produk Amazon ke dalam 3 kategori:

| Label | Keterangan | Sumber Score |
|-------|-----------|-------------|
| 😊 **Positive** | Ulasan positif, pelanggan puas | Score 4-5 |
| 😐 **Neutral** | Ulasan netral, campuran | Score 3 |
| 😡 **Negative** | Ulasan negatif, pelanggan kecewa | Score 1-2 |

### Fitur Utama:
- ✅ **Prediksi Real-time** — Analisis sentimen satu ulasan secara instan
- ✅ **Analisis Batch** — Upload CSV untuk analisis massal
- ✅ **Visualisasi Performa** — Grafik training history dan evaluasi model
- ✅ **Dual Model** — Pilih antara LSTM atau GRU
- ✅ **Export Hasil** — Download hasil dalam format CSV/Excel

---

## 🏗️ Arsitektur Model

### LSTM (Long Short-Term Memory)
```
Input Text → Preprocessing → Embedding(128) → BiLSTM(2 layers, 256 hidden) → Dropout(0.3) → FC(512→128) → ReLU → FC(128→3) → Output
```

### GRU (Gated Recurrent Unit)
```
Input Text → Preprocessing → Embedding(128) → BiGRU(2 layers, 256 hidden) → Dropout(0.3) → FC(512→128) → ReLU → FC(128→3) → Output
```

### Spesifikasi Model:
| Parameter | Nilai |
|-----------|-------|
| Embedding Dimension | 128 |
| Hidden Dimension | 256 |
| Jumlah Layer | 2 |
| Bidirectional | Ya |
| Dropout | 0.3 |
| Max Vocab Size | 30,000 |
| Max Sequence Length | 200 |
| Output Classes | 3 (Negative, Neutral, Positive) |

---

## 💻 Cara Instalasi

### Prasyarat
- Python 3.8 atau lebih baru
- pip (Python package manager)
- (Opsional) CUDA-compatible GPU untuk training lebih cepat

### Langkah Instalasi

1. **Clone atau download repository ini**
   ```bash
   cd /path/to/project
   ```

2. **Buat virtual environment (disarankan)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # atau
   venv\Scripts\activate     # Windows
   ```

3. **Install dependencies**
   ```bash
   cd sentiment_amazon
   pip install -r requirements.txt
   ```

4. **Siapkan dataset**
   - Download dataset dari [Kaggle - Amazon Product Reviews](https://www.kaggle.com/datasets/arhamrumi/amazon-product-reviews)
   - Letakkan file `Reviews.csv` di folder `data/` (satu level di atas folder `sentiment_amazon/`)
   
   Struktur folder yang diharapkan:
   ```
   project_root/
   ├── data/
   │   └── Reviews.csv       ← Dataset di sini
   └── sentiment_amazon/
       ├── app.py
       ├── model.py
       ├── preprocessing.py
       ├── train.py
       └── ...
   ```

---

## 🏋️ Cara Menjalankan Training

### Training Model LSTM
```bash
python train.py --model lstm --epochs 10
```

### Training Model GRU
```bash
python train.py --model gru --epochs 10
```

### Parameter Training Lengkap
```bash
python train.py --model lstm \
                --epochs 10 \
                --batch_size 64 \
                --lr 0.001 \
                --embed_dim 128 \
                --hidden_dim 256 \
                --patience 3 \
                --max_grad_norm 5 \
                --sample_size 50000
```

### Daftar Argumen:
| Argumen | Default | Deskripsi |
|---------|---------|-----------|
| `--model` | `lstm` | Tipe model: `lstm` atau `gru` |
| `--epochs` | `10` | Jumlah epoch training |
| `--batch_size` | `64` | Ukuran batch |
| `--lr` | `0.001` | Learning rate |
| `--embed_dim` | `128` | Dimensi embedding |
| `--hidden_dim` | `256` | Dimensi hidden state |
| `--patience` | `3` | Patience untuk early stopping |
| `--max_grad_norm` | `5.0` | Max gradient norm (clipping) |
| `--sample_size` | `50000` | Jumlah sampel data |

### Output Training:
Setelah training selesai, file-file berikut akan dibuat:
- `saved_model/lstm_model.pth` atau `saved_model/gru_model.pth` — Model terbaik
- `saved_model/vocab.pkl` — Vocabulary
- `saved_model/label_encoder.pkl` — Label encoder
- `results/training_history.json` — History metrik per epoch
- `results/confusion_matrix.png` — Gambar confusion matrix
- `results/classification_report.json` — Laporan klasifikasi detail

---

## 🚀 Cara Menjalankan Aplikasi

1. **Pastikan model sudah ditraining** (lihat langkah di atas)

2. **Jalankan Streamlit**
   ```bash
   streamlit run app.py
   ```

3. **Buka browser** di alamat yang ditampilkan (biasanya `http://localhost:8501`)

4. **Dalam aplikasi:**
   - Pilih model (LSTM/GRU) di sidebar
   - Klik "🔄 Load Model" untuk memuat model
   - Gunakan halaman Prediksi untuk analisis satu ulasan
   - Gunakan halaman Analisis Batch untuk analisis massal

---

## 📁 Struktur Project

```
sentiment_amazon/
│
├── app.py                    # Aplikasi Streamlit (UI)
├── model.py                  # Arsitektur LSTM & GRU (PyTorch)
├── preprocessing.py          # Text cleaning & tokenisasi
├── train.py                  # Script training model
├── requirements.txt          # Dependencies Python
├── README.md                 # Dokumentasi ini
│
├── saved_model/              # (dibuat setelah training)
│   ├── lstm_model.pth        # Model LSTM tersimpan
│   ├── gru_model.pth         # Model GRU tersimpan
│   ├── vocab.pkl             # Vocabulary
│   └── label_encoder.pkl     # Label encoder
│
├── data/                     # (di level parent)
│   └── Reviews.csv           # Dataset Amazon Reviews
│
└── results/                  # (dibuat setelah training)
    ├── training_history.json # Loss & accuracy per epoch
    ├── confusion_matrix.png  # Gambar confusion matrix
    └── classification_report.json  # Laporan klasifikasi
```

### Penjelasan File:

| File | Fungsi |
|------|--------|
| `model.py` | Mendefinisikan arsitektur `LSTMSentiment` dan `GRUSentiment` menggunakan PyTorch |
| `preprocessing.py` | Berisi fungsi pembersihan teks, vocabulary builder, dan dataset class |
| `train.py` | Script training lengkap dengan early stopping, gradient clipping, dan evaluasi |
| `app.py` | Aplikasi web Streamlit dengan 4 halaman interaktif |

---

## 📊 Hasil Eksperimen

### Preprocessing:
- Dataset: Amazon Product Reviews (568K+ ulasan)
- Sampel: 50,000 ulasan (stratified sampling)
- Split: 70% train / 15% validation / 15% test
- Vocabulary: max 30,000 kata (min freq: 2)
- Max sequence length: 200 token

### Konfigurasi Training:
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss (dengan class weights)
- Gradient clipping: max_norm=5
- Early stopping: patience=3
- Batch size: 64

### Catatan:
- Hasil akurasi aktual akan ditampilkan setelah proses training dijalankan
- Training di CPU memerlukan waktu ~10-15 menit per epoch
- Training di GPU (CUDA) memerlukan waktu ~1-2 menit per epoch
- Gunakan class weighting untuk mengatasi imbalance dataset

---

## 📚 Referensi

1. **Hochreiter, S., & Schmidhuber, J. (1997)**. "Long Short-Term Memory." *Neural Computation*, 9(8), 1735-1780.
2. **Cho, K., et al. (2014)**. "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation." *arXiv:1406.1078*.
3. **Materi PPT Pertemuan 10** — Recurrent Neural Networks (RNN, LSTM, GRU), Kecerdasan Buatan, Magister Informatika.
4. **PyTorch Documentation** — https://pytorch.org/docs/
5. **Streamlit Documentation** — https://docs.streamlit.io/
6. **Dataset: Amazon Product Reviews** — https://www.kaggle.com/datasets/arhamrumi/amazon-product-reviews

---

## 🛠️ Tech Stack

| Teknologi | Versi | Kegunaan |
|-----------|-------|----------|
| PyTorch | ≥ 2.0.0 | Framework deep learning |
| Streamlit | ≥ 1.28.0 | Web framework |
| Pandas | ≥ 1.5.0 | Manipulasi data |
| NumPy | ≥ 1.24.0 | Komputasi numerik |
| Scikit-learn | ≥ 1.2.0 | Evaluasi & split data |
| Matplotlib | ≥ 3.6.0 | Visualisasi |
| Seaborn | ≥ 0.12.0 | Visualisasi statistik |
| Plotly | ≥ 5.13.0 | Visualisasi interaktif |
| tqdm | ≥ 4.65.0 | Progress bar |
| openpyxl | ≥ 3.1.0 | Export Excel |

---

<p align="center">
  Dibuat untuk tugas <b>Kecerdasan Buatan</b> — Magister Informatika<br>
  Dosen: <b>Dr. Oky Dwi Nurhayati</b>
</p>
