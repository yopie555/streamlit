"""
app.py - Aplikasi Streamlit untuk Amazon Review Sentiment Analysis

Aplikasi web interaktif untuk menganalisis sentimen ulasan produk Amazon
menggunakan model LSTM dan GRU. Fitur utama:
1. Prediksi sentimen satu teks
2. Analisis batch dari file CSV
3. Visualisasi performa model
4. Informasi tentang proyek

Cara menjalankan:
    streamlit run app.py
"""

import os
import sys
import json
import time
import pickle
import io

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn.functional as F

# Import modul lokal
from model import LSTMSentiment, GRUSentiment, count_parameters, get_model
from preprocessing import (
    clean_text,
    tokenize,
    preprocess_single_text,
    load_vocab,
    load_label_encoder,
    Vocabulary,
    SENTIMENT_LABELS,
    SENTIMENT_EMOJIS,
    MAX_SEQ_LENGTH,
    PAD_IDX
)

# =====================================================================
# KONFIGURASI HALAMAN
# =====================================================================

st.set_page_config(
    page_title="Amazon Review Sentiment Analyzer",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================================
# CUSTOM CSS
# =====================================================================

st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Aplikasi utama */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Card styling */
    .card {
        background: white;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        margin-bottom: 16px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.12);
    }
    
    /* Hasil prediksi */
    .result-positive {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 5px solid #28a745;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    .result-negative {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 5px solid #dc3545;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    .result-neutral {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%);
        border-left: 5px solid #ffc107;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
    }
    
    /* Emoji besar */
    .big-emoji {
        font-size: 64px;
        margin-bottom: 8px;
    }
    
    /* Label sentimen */
    .sentiment-label {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 8px;
    }
    
    /* Confidence text */
    .confidence-text {
        font-size: 16px;
        color: #555;
    }
    
    /* Metric card */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 12px;
    }
    .metric-card h3 {
        font-size: 14px;
        font-weight: 400;
        margin: 0;
        opacity: 0.9;
    }
    .metric-card h2 {
        font-size: 28px;
        font-weight: 700;
        margin: 8px 0 0 0;
    }
    
    /* Tombol custom */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
        border: none;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    /* Contoh ulasan */
    .example-review {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 8px;
        cursor: pointer;
        border: 1px solid #e9ecef;
        transition: all 0.2s ease;
    }
    .example-review:hover {
        background: #e9ecef;
        border-color: #dee2e6;
    }
    
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 20px 0;
        margin-bottom: 20px;
    }
    .main-header h1 {
        font-size: 32px;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3,
    [data-testid="stSidebar"] .stMarkdown li {
        color: #e0e0e0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #999;
        font-size: 12px;
        border-top: 1px solid #eee;
        margin-top: 40px;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    /* Progress bar warna */
    .positive-bar { color: #28a745; }
    .negative-bar { color: #dc3545; }
    .neutral-bar  { color: #ffc107; }
    
    /* About section */
    .tech-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: 500;
        margin: 4px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# PATH KONFIGURASI
# =====================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODEL_DIR = os.path.join(BASE_DIR, 'saved_model')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')


# =====================================================================
# FUNGSI LOAD MODEL
# =====================================================================

@st.cache_resource
def load_model_cached(model_type):
    """
    Memuat model yang sudah ditraining.
    Menggunakan @st.cache_resource agar tidak reload setiap interaksi.
    
    Args:
        model_type (str): Tipe model ('lstm' atau 'gru')
    
    Returns:
        tuple: (model, vocab, label_encoder, model_info) atau (None, None, None, None) jika gagal
    """
    try:
        # Path file
        model_path = os.path.join(SAVED_MODEL_DIR, f'{model_type.lower()}_model.pth')
        vocab_path = os.path.join(SAVED_MODEL_DIR, 'vocab.pkl')
        label_encoder_path = os.path.join(SAVED_MODEL_DIR, 'label_encoder.pkl')
        
        # Cek file ada
        if not os.path.exists(model_path):
            return None, None, None, {"error": f"File model tidak ditemukan: {model_path}"}
        if not os.path.exists(vocab_path):
            return None, None, None, {"error": f"File vocabulary tidak ditemukan: {vocab_path}"}
        if not os.path.exists(label_encoder_path):
            return None, None, None, {"error": f"File label encoder tidak ditemukan: {label_encoder_path}"}
        
        # Load vocab
        vocab = load_vocab(vocab_path)
        
        # Load label encoder
        label_encoder = load_label_encoder(label_encoder_path)
        
        # Load checkpoint
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        
        # Buat model
        model = get_model(
            model_type=checkpoint.get('model_type', model_type),
            vocab_size=checkpoint.get('vocab_size', len(vocab)),
            embed_dim=checkpoint.get('embed_dim', 128),
            hidden_dim=checkpoint.get('hidden_dim', 256),
            output_dim=checkpoint.get('output_dim', 3),
            n_layers=checkpoint.get('n_layers', 2),
            dropout=checkpoint.get('dropout', 0.3),
            pad_idx=0
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        # Info model
        model_info = {
            'model_type': model_type.upper(),
            'n_parameters': count_parameters(model),
            'vocab_size': len(vocab),
            'best_val_acc': checkpoint.get('best_val_acc', 'N/A'),
            'epoch': checkpoint.get('epoch', 'N/A'),
            'device': str(device)
        }
        
        # Load test accuracy dari history jika ada
        history_path = os.path.join(RESULTS_DIR, 'training_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
            model_info['test_accuracy'] = history.get('test_accuracy', 'N/A')
            model_info['macro_f1'] = history.get('macro_f1', 'N/A')
            model_info['training_time'] = history.get('training_time_seconds', 'N/A')
        
        return model, vocab, label_encoder, model_info
        
    except Exception as e:
        return None, None, None, {"error": str(e)}


def predict_sentiment(model, vocab, text, device=None):
    """
    Memprediksi sentimen dari satu teks.
    
    Args:
        model: Model PyTorch
        vocab: Objek Vocabulary
        text: Teks ulasan
        device: Device (CPU/GPU)
    
    Returns:
        dict: Hasil prediksi berisi label, confidence, probabilities
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Validasi input
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    
    if len(cleaned) == 0:
        return {"error": "Teks kosong setelah preprocessing"}
    
    if len(tokens) < 3:
        return {"error": "Teks terlalu pendek (minimal 3 kata setelah preprocessing)"}
    
    # Preprocess
    input_tensor = preprocess_single_text(text, vocab, MAX_SEQ_LENGTH)
    input_tensor = input_tensor.to(device)
    
    # Prediksi
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
    
    probs = probabilities.cpu().numpy()[0]
    predicted_class = int(np.argmax(probs))
    
    return {
        'label': predicted_class,
        'sentiment': SENTIMENT_LABELS[predicted_class],
        'emoji': SENTIMENT_EMOJIS[predicted_class],
        'confidence': float(probs[predicted_class]),
        'probabilities': {
            'Negative': float(probs[0]),
            'Neutral': float(probs[1]),
            'Positive': float(probs[2])
        }
    }


# =====================================================================
# HALAMAN 1: PREDIKSI SENTIMEN
# =====================================================================

def page_prediction():
    """Halaman prediksi sentimen untuk satu teks."""
    
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Prediksi Sentimen</h1>
        <p style="color: #666; font-size: 16px;">
            Masukkan ulasan produk Amazon dan dapatkan analisis sentimen secara real-time
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Cek model sudah dimuat
    if 'model' not in st.session_state or st.session_state.model is None:
        st.warning("⚠️ Model belum dimuat. Silakan muat model dari sidebar terlebih dahulu.")
        return
    
    model = st.session_state.model
    vocab = st.session_state.vocab
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Contoh ulasan (definisikan sebelum widget)
    example_positive = "This product is amazing! Best purchase I've ever made. The quality is outstanding and it works perfectly. Highly recommend to everyone!"
    example_negative = "Terrible quality, broke after one day of use. Complete waste of money. Do not buy this product. Very disappointed with the purchase."
    example_neutral = "Product is okay, nothing special about it. It does what it's supposed to do but nothing extraordinary. Average quality for the price."
    
    # Cek apakah ada contoh yang dipilih (set SEBELUM widget dirender)
    if 'pending_example' in st.session_state and st.session_state.pending_example:
        st.session_state.review_input = st.session_state.pending_example
        st.session_state.pending_example = ""
    
    # Layout 2 kolom
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("📝 Input Ulasan")
        
        # Text area - nilai dikontrol via session_state key
        review_text = st.text_area(
            "Masukkan ulasan produk Amazon...",
            height=200,
            max_chars=1000,
            key="review_input",
            placeholder="Ketik atau paste ulasan produk di sini..."
        )
        
        # Character counter
        char_count = len(review_text) if review_text else 0
        st.caption(f"📊 {char_count}/1000 karakter")
        
        # Tombol analisis
        analyze_btn = st.button("🔍 Analisis Sentimen", use_container_width=True, type="primary")
        
        # Contoh ulasan
        st.markdown("---")
        st.subheader("💡 Contoh Ulasan")
        
        col_ex1, col_ex2, col_ex3 = st.columns(3)
        with col_ex1:
            if st.button("😊 Contoh Positif", use_container_width=True):
                st.session_state.pending_example = example_positive
                st.rerun()
        with col_ex2:
            if st.button("😡 Contoh Negatif", use_container_width=True):
                st.session_state.pending_example = example_negative
                st.rerun()
        with col_ex3:
            if st.button("😐 Contoh Netral", use_container_width=True):
                st.session_state.pending_example = example_neutral
                st.rerun()
    
    with col2:
        st.subheader("📊 Hasil Analisis")
        
        if analyze_btn and review_text:
            try:
                with st.spinner("🔄 Menganalisis sentimen..."):
                    result = predict_sentiment(model, vocab, review_text, device)
                
                if 'error' in result:
                    st.error(f"❌ {result['error']}")
                    return
                
                # Simpan hasil ke session state
                st.session_state.last_result = result
                
            except Exception as e:
                st.error(f"❌ Terjadi kesalahan: {str(e)}")
                return
        
        # Tampilkan hasil
        if 'last_result' in st.session_state and st.session_state.last_result:
            result = st.session_state.last_result
            
            # Card hasil
            sentiment = result['sentiment']
            css_class = f"result-{sentiment.lower()}"
            
            st.markdown(f"""
            <div class="{css_class}">
                <div class="big-emoji">{result['emoji']}</div>
                <div class="sentiment-label">{result['sentiment'].upper()}</div>
                <div class="confidence-text">Confidence: {result['confidence']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Progress bars confidence
            st.markdown("**📊 Distribusi Confidence:**")
            
            probs = result['probabilities']
            
            # Positive
            st.markdown(f"😊 **Positive**")
            st.progress(probs['Positive'], text=f"{probs['Positive']*100:.1f}%")
            
            # Neutral
            st.markdown(f"😐 **Neutral**")
            st.progress(probs['Neutral'], text=f"{probs['Neutral']*100:.1f}%")
            
            # Negative
            st.markdown(f"😡 **Negative**")
            st.progress(probs['Negative'], text=f"{probs['Negative']*100:.1f}%")
            
            # Interpretasi
            st.markdown("---")
            st.markdown("**💬 Interpretasi:**")
            if sentiment == "Positive":
                st.success("✅ Ulasan ini menunjukkan **kepuasan pelanggan yang tinggi** terhadap produk.")
                st.balloons()
            elif sentiment == "Negative":
                st.error("⛔ Ulasan ini menunjukkan **ketidakpuasan pelanggan** terhadap produk.")
            else:
                st.info("ℹ️ Ulasan ini bersifat **netral atau campuran** terhadap produk.")
        else:
            st.info("👆 Masukkan ulasan dan klik 'Analisis Sentimen' untuk melihat hasil")


# =====================================================================
# HALAMAN 2: ANALISIS BATCH
# =====================================================================

def page_batch_analysis():
    """Halaman analisis batch dari file CSV."""
    
    st.markdown("""
    <div class="main-header">
        <h1>📊 Analisis Batch</h1>
        <p style="color: #666; font-size: 16px;">
            Upload file CSV untuk menganalisis sentimen banyak ulasan sekaligus
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Cek model
    if 'model' not in st.session_state or st.session_state.model is None:
        st.warning("⚠️ Model belum dimuat. Silakan muat model dari sidebar terlebih dahulu.")
        return
    
    model = st.session_state.model
    vocab = st.session_state.vocab
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Format file
    st.info("""
    📋 **Format file yang diterima:**
    - File CSV dengan kolom bernama **"text"** atau **"review"**
    - Setiap baris berisi satu ulasan produk
    - Encoding UTF-8
    """)
    
    # Upload file
    uploaded_file = st.file_uploader(
        "📁 Upload file CSV",
        type=['csv'],
        help="Upload file CSV dengan kolom 'text' atau 'review'"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Cari kolom teks
            text_column = None
            for col in df.columns:
                if col.lower() in ['text', 'review', 'reviews', 'comment', 'content']:
                    text_column = col
                    break
            
            if text_column is None:
                st.error("❌ Kolom 'text' atau 'review' tidak ditemukan dalam file CSV!")
                st.write("Kolom yang tersedia:", list(df.columns))
                return
            
            # Preview data
            st.subheader("👁️ Preview Data")
            st.dataframe(df.head(), use_container_width=True)
            
            # Metric
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📊 Total Data", f"{len(df):,}")
            with col2:
                est_time = len(df) * 0.01  # Estimasi kasar
                st.metric("⏱️ Estimasi Waktu", f"~{max(1, int(est_time))} detik")
            
            # Tombol analisis
            if st.button("🚀 Mulai Analisis Batch", use_container_width=True, type="primary"):
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, row in enumerate(df[text_column]):
                    try:
                        if pd.isna(row) or str(row).strip() == '':
                            results.append({
                                'sentiment': 'N/A',
                                'confidence': 0.0,
                                'emoji': '❓',
                                'prob_positive': 0.0,
                                'prob_neutral': 0.0,
                                'prob_negative': 0.0
                            })
                        else:
                            result = predict_sentiment(model, vocab, str(row), device)
                            if 'error' in result:
                                results.append({
                                    'sentiment': 'Error',
                                    'confidence': 0.0,
                                    'emoji': '⚠️',
                                    'prob_positive': 0.0,
                                    'prob_neutral': 0.0,
                                    'prob_negative': 0.0
                                })
                            else:
                                results.append({
                                    'sentiment': result['sentiment'],
                                    'confidence': result['confidence'],
                                    'emoji': result['emoji'],
                                    'prob_positive': result['probabilities']['Positive'],
                                    'prob_neutral': result['probabilities']['Neutral'],
                                    'prob_negative': result['probabilities']['Negative']
                                })
                    except Exception:
                        results.append({
                            'sentiment': 'Error',
                            'confidence': 0.0,
                            'emoji': '⚠️',
                            'prob_positive': 0.0,
                            'prob_neutral': 0.0,
                            'prob_negative': 0.0
                        })
                    
                    progress = (i + 1) / len(df)
                    progress_bar.progress(progress)
                    status_text.text(f"Memproses {i+1}/{len(df)} ulasan...")
                
                status_text.text("✅ Analisis selesai!")
                
                # Buat dataframe hasil
                result_df = pd.DataFrame(results)
                result_df.insert(0, 'No', range(1, len(result_df) + 1))
                result_df.insert(1, 'Review', df[text_column].apply(
                    lambda x: str(x)[:100] + "..." if len(str(x)) > 100 else str(x)
                ))
                
                # Simpan ke session state
                st.session_state.batch_results = result_df
                st.session_state.batch_full_df = df
                st.session_state.batch_text_column = text_column
        
        except Exception as e:
            st.error(f"❌ Error membaca file: {str(e)}")
            return
    
    # Tampilkan hasil batch
    if 'batch_results' in st.session_state and st.session_state.batch_results is not None:
        result_df = st.session_state.batch_results
        
        st.markdown("---")
        st.subheader("📊 Hasil Analisis")
        
        # Filter sentimen
        sentiment_filter = st.multiselect(
            "🔍 Filter Sentimen:",
            options=['Positive', 'Negative', 'Neutral', 'N/A', 'Error'],
            default=['Positive', 'Negative', 'Neutral']
        )
        
        filtered_df = result_df[result_df['sentiment'].isin(sentiment_filter)]
        
        # Tabel hasil
        st.dataframe(
            filtered_df[['No', 'Review', 'sentiment', 'confidence', 'emoji']].rename(
                columns={
                    'sentiment': 'Sentiment',
                    'confidence': 'Confidence',
                    'emoji': 'Emoji'
                }
            ),
            use_container_width=True,
            height=400
        )
        
        # Metric cards
        valid_results = result_df[result_df['sentiment'].isin(['Positive', 'Negative', 'Neutral'])]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            pos_count = len(valid_results[valid_results['sentiment'] == 'Positive'])
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745, #20c997);">
                <h3>😊 Positive</h3>
                <h2>{pos_count}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            neg_count = len(valid_results[valid_results['sentiment'] == 'Negative'])
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #dc3545, #e74c3c);">
                <h3>😡 Negative</h3>
                <h2>{neg_count}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            neu_count = len(valid_results[valid_results['sentiment'] == 'Neutral'])
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #ffc107, #f39c12);">
                <h3>😐 Neutral</h3>
                <h2>{neu_count}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Charts
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("🥧 Distribusi Sentimen")
            sentiment_counts = valid_results['sentiment'].value_counts()
            fig_pie = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                color=sentiment_counts.index,
                color_discrete_map={
                    'Positive': '#28a745',
                    'Neutral': '#ffc107',
                    'Negative': '#dc3545'
                },
                hole=0.4
            )
            fig_pie.update_layout(
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col_chart2:
            st.subheader("📊 Confidence Rata-rata")
            avg_conf = valid_results.groupby('sentiment')['confidence'].mean()
            fig_bar = px.bar(
                x=avg_conf.index,
                y=avg_conf.values,
                color=avg_conf.index,
                color_discrete_map={
                    'Positive': '#28a745',
                    'Neutral': '#ffc107',
                    'Negative': '#dc3545'
                },
                labels={'x': 'Sentimen', 'y': 'Rata-rata Confidence'}
            )
            fig_bar.update_layout(
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(range=[0, 1])
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Download
        st.markdown("---")
        st.subheader("⬇️ Download Hasil")
        
        # Siapkan data download
        download_df = st.session_state.batch_full_df.copy()
        download_df['Sentiment'] = result_df['sentiment'].values
        download_df['Confidence'] = result_df['confidence'].values
        download_df['Prob_Positive'] = result_df['prob_positive'].values
        download_df['Prob_Neutral'] = result_df['prob_neutral'].values
        download_df['Prob_Negative'] = result_df['prob_negative'].values
        
        col_dl1, col_dl2 = st.columns(2)
        
        with col_dl1:
            csv_data = download_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Download Hasil CSV",
                data=csv_data,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col_dl2:
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                download_df.to_excel(writer, index=False, sheet_name='Results')
            buffer.seek(0)
            
            st.download_button(
                "⬇️ Download Hasil Excel",
                data=buffer.getvalue(),
                file_name="sentiment_analysis_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )


# =====================================================================
# HALAMAN 3: PERFORMA MODEL
# =====================================================================

def page_model_performance():
    """Halaman visualisasi performa model."""
    
    st.markdown("""
    <div class="main-header">
        <h1>📈 Performa Model</h1>
        <p style="color: #666; font-size: 16px;">
            Visualisasi metrik training dan evaluasi model
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    history_path = os.path.join(RESULTS_DIR, 'training_history.json')
    report_path = os.path.join(RESULTS_DIR, 'classification_report.json')
    cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
    
    if not os.path.exists(history_path):
        st.warning("⚠️ Data training history belum tersedia. Jalankan `train.py` terlebih dahulu.")
        st.code("python train.py --model lstm --epochs 10", language="bash")
        return
    
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Tabs
    tab1, tab2 = st.tabs(["📊 Training History", "🧪 Evaluasi Model"])
    
    with tab1:
        st.subheader("📊 Training History")
        
        epochs = list(range(1, len(history['train_loss']) + 1))
        
        # Loss chart
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**📉 Loss per Epoch**")
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=history['train_loss'],
                mode='lines+markers', name='Training Loss',
                line=dict(color='#667eea', width=2),
                marker=dict(size=6)
            ))
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=history['val_loss'],
                mode='lines+markers', name='Validation Loss',
                line=dict(color='#e74c3c', width=2),
                marker=dict(size=6)
            ))
            fig_loss.update_layout(
                xaxis_title='Epoch',
                yaxis_title='Loss',
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
                hovermode='x unified'
            )
            st.plotly_chart(fig_loss, use_container_width=True)
        
        with col2:
            st.markdown("**📈 Accuracy per Epoch**")
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=history['train_acc'],
                mode='lines+markers', name='Training Accuracy',
                line=dict(color='#28a745', width=2),
                marker=dict(size=6)
            ))
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=history['val_acc'],
                mode='lines+markers', name='Validation Accuracy',
                line=dict(color='#ffc107', width=2),
                marker=dict(size=6)
            ))
            fig_acc.update_layout(
                xaxis_title='Epoch',
                yaxis_title='Accuracy',
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99),
                hovermode='x unified'
            )
            st.plotly_chart(fig_acc, use_container_width=True)
        
        # Best epoch
        best_epoch = history.get('best_epoch', 'N/A')
        best_val_acc = history.get('best_val_acc', 'N/A')
        st.success(f"🏆 **Epoch terbaik: {best_epoch}** dengan Validation Accuracy: **{best_val_acc}**")
        
        # Tabel ringkasan
        st.markdown("**📋 Ringkasan Per Epoch**")
        epoch_df = pd.DataFrame({
            'Epoch': epochs,
            'Train Loss': history['train_loss'],
            'Train Acc': history['train_acc'],
            'Val Loss': history['val_loss'],
            'Val Acc': history['val_acc']
        })
        st.dataframe(epoch_df, use_container_width=True, hide_index=True)
    
    with tab2:
        st.subheader("🧪 Evaluasi Model")
        
        # Confusion Matrix
        if os.path.exists(cm_path):
            st.markdown("**🔲 Confusion Matrix**")
            st.image(cm_path, use_container_width=True)
        
        # Classification Report
        if os.path.exists(report_path):
            with open(report_path, 'r') as f:
                report = json.load(f)
            
            st.markdown("**📋 Classification Report**")
            
            # Buat tabel dari report
            classes = ['Negative', 'Neutral', 'Positive']
            report_data = []
            min_f1 = float('inf')
            min_f1_class = ''
            
            for cls in classes:
                if cls in report:
                    f1 = report[cls]['f1-score']
                    if f1 < min_f1:
                        min_f1 = f1
                        min_f1_class = cls
                    report_data.append({
                        'Class': cls,
                        'Precision': f"{report[cls]['precision']:.4f}",
                        'Recall': f"{report[cls]['recall']:.4f}",
                        'F1-Score': f"{report[cls]['f1-score']:.4f}",
                        'Support': int(report[cls]['support'])
                    })
            
            report_df = pd.DataFrame(report_data)
            st.dataframe(report_df, use_container_width=True, hide_index=True)
            
            if min_f1_class:
                st.warning(f"⚠️ Kelas dengan F1-Score terendah: **{min_f1_class}** ({min_f1:.4f})")
        
        # Metric cards
        st.markdown("**📊 Metrik Utama**")
        col1, col2, col3, col4 = st.columns(4)
        
        test_acc = history.get('test_accuracy', 'N/A')
        macro_f1 = history.get('macro_f1', 'N/A')
        weighted_f1 = history.get('weighted_f1', 'N/A')
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Accuracy</h3>
                <h2>{test_acc if isinstance(test_acc, str) else f'{test_acc:.4f}'}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745, #20c997);">
                <h3>📊 Macro F1</h3>
                <h2>{macro_f1 if isinstance(macro_f1, str) else f'{macro_f1:.4f}'}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #ffc107, #f39c12);">
                <h3>📊 Weighted F1</h3>
                <h2>{weighted_f1 if isinstance(weighted_f1, str) else f'{weighted_f1:.4f}'}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            training_time = history.get('training_time_seconds', 'N/A')
            time_str = f"{training_time:.0f}s" if isinstance(training_time, (int, float)) else training_time
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #e74c3c, #c0392b);">
                <h3>⏱️ Training Time</h3>
                <h2>{time_str}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Perbandingan LSTM vs GRU
        st.markdown("---")
        st.subheader("⚔️ Perbandingan LSTM vs GRU")
        
        # Cek apakah kedua model tersedia
        lstm_history_exists = os.path.exists(history_path)
        
        comparison_data = {
            'Metrik': ['Test Accuracy', 'Macro F1-Score', 'Weighted F1-Score', 
                       'Training Time', 'Parameters', 'Best Epoch'],
        }
        
        # Data dari model yang sudah ditraining
        model_type = history.get('model_type', 'unknown').upper()
        model_data = [
            f"{test_acc:.4f}" if isinstance(test_acc, (int, float)) else str(test_acc),
            f"{macro_f1:.4f}" if isinstance(macro_f1, (int, float)) else str(macro_f1),
            f"{weighted_f1:.4f}" if isinstance(weighted_f1, (int, float)) else str(weighted_f1),
            time_str,
            f"{history.get('n_parameters', 'N/A'):,}" if isinstance(history.get('n_parameters'), int) else 'N/A',
            str(history.get('best_epoch', 'N/A'))
        ]
        
        comparison_data[model_type] = model_data
        
        # Jika model lain belum ditraining
        other_model = 'GRU' if model_type == 'LSTM' else 'LSTM'
        comparison_data[other_model] = ['Belum ditraining'] * 6
        
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        
        st.info(f"💡 Untuk membandingkan kedua model, jalankan training untuk model {other_model}:\n"
                f"```\npython train.py --model {other_model.lower()} --epochs 10\n```")


# =====================================================================
# HALAMAN 4: TENTANG
# =====================================================================

def page_about():
    """Halaman informasi tentang proyek."""
    
    st.markdown("""
    <div class="main-header">
        <h1>ℹ️ Tentang Proyek</h1>
        <p style="color: #666; font-size: 16px;">
            Informasi lengkap tentang proyek Sentiment Analysis
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Deskripsi proyek
    st.subheader("📖 Deskripsi Proyek")
    st.markdown("""
    Proyek ini merupakan aplikasi **Sentiment Analysis** pada ulasan produk Amazon 
    menggunakan arsitektur **Recurrent Neural Network (RNN)**, khususnya **LSTM 
    (Long Short-Term Memory)** dan **GRU (Gated Recurrent Unit)**. 
    
    Aplikasi ini dapat mengklasifikasikan ulasan produk ke dalam 3 kategori sentimen:
    - 😊 **Positive** — Ulasan positif yang menunjukkan kepuasan pelanggan
    - 😐 **Neutral** — Ulasan netral atau campuran
    - 😡 **Negative** — Ulasan negatif yang menunjukkan ketidakpuasan
    """)
    
    # Arsitektur model
    st.markdown("---")
    st.subheader("🏗️ Arsitektur Model")
    
    st.graphviz_chart('''
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fontname="Inter"];
            
            A [label="Input Text", fillcolor="#e3f2fd"];
            B [label="Preprocessing\\n(Clean & Tokenize)", fillcolor="#f3e5f5"];
            C [label="Embedding\\n(128 dim)", fillcolor="#e8f5e9"];
            D [label="BiLSTM/BiGRU\\n(2 layers, 256 hidden)", fillcolor="#fff3e0"];
            E [label="Dropout\\n(0.3)", fillcolor="#fce4ec"];
            F [label="FC Layer\\n(512→128→3)", fillcolor="#e0f7fa"];
            G [label="Softmax", fillcolor="#f1f8e9"];
            H [label="Sentiment\\n(Pos/Neu/Neg)", fillcolor="#e8eaf6"];
            
            A -> B -> C -> D -> E -> F -> G -> H;
        }
    ''')
    
    # Dataset
    st.markdown("---")
    st.subheader("📦 Dataset")
    st.markdown("""
    **Amazon Product Reviews** dari Kaggle:
    - **Sumber**: [Kaggle - Amazon Product Reviews](https://www.kaggle.com/datasets/arhamrumi/amazon-product-reviews)
    - **Ukuran**: ~568,000 ulasan produk
    - **Sampel digunakan**: 50,000 ulasan (stratified sampling)
    - **Kolom utama**: 
        - `Text` — Teks ulasan produk
        - `Score` — Rating 1-5 yang dikonversi menjadi 3 kelas sentimen
    - **Konversi label**:
        - Score 1-2 → Negative (0)
        - Score 3 → Neutral (1)  
        - Score 4-5 → Positive (2)
    """)
    
    # Preprocessing
    st.markdown("---")
    st.subheader("🧹 Preprocessing")
    st.markdown("""
    Langkah-langkah preprocessing yang dilakukan:
    
    | No | Langkah | Deskripsi |
    |:--:|---------|-----------|
    | 1  | Lowercase | Mengubah semua karakter menjadi huruf kecil |
    | 2  | Hapus HTML | Menghapus tag HTML seperti `<br />` |
    | 3  | Hapus URL | Menghapus link/URL |
    | 4  | Hapus Karakter Spesial | Menghapus angka dan karakter non-alfabet |
    | 5  | Hapus Whitespace | Menghapus spasi berlebih |
    | 6  | Tokenisasi | Memecah teks menjadi kata-kata |
    | 7  | Vocabulary | Membangun vocab (max 30K, min freq 2) |
    | 8  | Padding | Pad/truncate ke panjang 200 token |
    """)
    
    # Perbandingan RNN vs LSTM vs GRU
    st.markdown("---")
    st.subheader("📚 Perbandingan RNN vs LSTM vs GRU")
    st.markdown("*(Sesuai materi PPT Pertemuan 10)*")
    
    comparison = {
        'Aspek': [
            'Struktur Gate',
            'Kemampuan Memory',
            'Vanishing Gradient',
            'Jumlah Parameter',
            'Kecepatan Training',
            'Cell State',
            'Gate yang Digunakan',
            'Cocok untuk'
        ],
        'RNN Standar': [
            'Tidak ada gate',
            'Memory jangka pendek',
            'Sangat rentan',
            'Paling sedikit',
            'Paling cepat',
            'Tidak ada',
            'Tidak ada',
            'Sekuens pendek'
        ],
        'LSTM': [
            '3 gate (forget, input, output)',
            'Memory jangka panjang & pendek',
            'Teratasi dengan baik',
            'Paling banyak (4x RNN)',
            'Paling lambat',
            'Ada (terpisah dari hidden state)',
            'Forget Gate, Input Gate, Output Gate',
            'Sekuens panjang, NLP kompleks'
        ],
        'GRU': [
            '2 gate (reset, update)',
            'Memory jangka panjang & pendek',
            'Teratasi dengan baik',
            'Lebih sedikit dari LSTM (3x RNN)',
            'Lebih cepat dari LSTM',
            'Tidak ada (gabung dengan hidden)',
            'Reset Gate, Update Gate',
            'Data terbatas, efisiensi penting'
        ]
    }
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
    
    # Tech stack
    st.markdown("---")
    st.subheader("🛠️ Tech Stack")
    
    st.markdown("""
    <div style="text-align: center; padding: 20px;">
        <span class="tech-badge">🔥 PyTorch</span>
        <span class="tech-badge">🎈 Streamlit</span>
        <span class="tech-badge">🐼 Pandas</span>
        <span class="tech-badge">📊 NumPy</span>
        <span class="tech-badge">🤖 Scikit-learn</span>
        <span class="tech-badge">📈 Seaborn</span>
        <span class="tech-badge">📊 Plotly</span>
        <span class="tech-badge">📋 Matplotlib</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Informasi pembuat
    st.markdown("---")
    st.subheader("👤 Informasi Pembuat")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        | Info | Detail |
        |------|--------|
        | **Nama** | *[Isi Nama Anda]* |
        | **Program** | Doctoral Informatika |
        | **Mata Kuliah** | Kecerdasan Buatan |
        | **Dosen** | Dr. Oky Dwi Nurhayati |
        """)
    
    with col2:
        st.markdown("""
        **📌 Tujuan Proyek:**
        
        Proyek ini dibuat sebagai tugas mata kuliah Kecerdasan Buatan 
        pada program Doctoral Informatika. Proyek ini mendemonstrasikan 
        penerapan deep learning (RNN/LSTM/GRU) untuk Natural Language 
        Processing (NLP), khususnya analisis sentimen pada ulasan produk.
        """)


# =====================================================================
# SIDEBAR
# =====================================================================

def render_sidebar():
    """Render sidebar navigasi dan kontrol model."""
    
    with st.sidebar:
        st.markdown("# 🛒 Amazon Sentiment")
        st.markdown("##### Analisis Sentimen Ulasan Produk")
        st.markdown("---")
        
        # Pilih model
        st.subheader("⚙️ Konfigurasi Model")
        model_choice = st.selectbox(
            "Pilih Model:",
            options=["LSTM", "GRU"],
            help="Pilih arsitektur model yang akan digunakan"
        )
        
        # Tombol load model
        if st.button("🔄 Load Model", use_container_width=True):
            with st.spinner(f"Memuat model {model_choice}..."):
                model, vocab, label_encoder, model_info = load_model_cached(model_choice.lower())
                
                if model is not None:
                    st.session_state.model = model
                    st.session_state.vocab = vocab
                    st.session_state.label_encoder = label_encoder
                    st.session_state.model_info = model_info
                    st.session_state.model_type = model_choice
                    st.success(f"✅ Model {model_choice} berhasil dimuat!")
                else:
                    st.session_state.model = None
                    error_msg = model_info.get('error', 'Unknown error') if model_info else 'Unknown error'
                    st.error(f"❌ Gagal memuat model: {error_msg}")
                    st.warning("⚠️ Model belum tersedia. Jalankan train.py terlebih dahulu:")
                    st.code(f"python train.py --model {model_choice.lower()} --epochs 10", language="bash")
        
        # Status model
        st.markdown("---")
        st.subheader("📊 Status Model")
        
        if 'model' in st.session_state and st.session_state.model is not None:
            st.success("✅ Model loaded")
            info = st.session_state.model_info
            
            st.markdown(f"""
            | Info | Nilai |
            |------|-------|
            | **Model** | {info.get('model_type', 'N/A')} |
            | **Parameters** | {info.get('n_parameters', 0):,} |
            | **Vocab Size** | {info.get('vocab_size', 0):,} |
            | **Test Acc** | {info.get('test_accuracy', 'N/A')} |
            | **Device** | {info.get('device', 'N/A')} |
            """)
        else:
            st.error("❌ Model not loaded")
            st.info("Klik 'Load Model' untuk memuat model")
        
        # Navigasi
        st.markdown("---")
        st.subheader("📑 Navigasi")
        
        page = st.radio(
            "Pilih Halaman:",
            options=[
                "🎯 Prediksi",
                "📊 Analisis Batch",
                "📈 Performa Model",
                "ℹ️ Tentang"
            ],
            label_visibility="collapsed"
        )
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #888; font-size: 11px; padding: 10px;">
            Dibuat untuk tugas<br>
            <b>Kecerdasan Buatan</b><br>
            Doctoral Informatika
        </div>
        """, unsafe_allow_html=True)
    
    return page


# =====================================================================
# MAIN APP
# =====================================================================

def main():
    """Fungsi utama aplikasi Streamlit."""
    
    # Inisialisasi session state
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'vocab' not in st.session_state:
        st.session_state.vocab = None
    if 'label_encoder' not in st.session_state:
        st.session_state.label_encoder = None
    if 'model_info' not in st.session_state:
        st.session_state.model_info = None
    if 'last_result' not in st.session_state:
        st.session_state.last_result = None
    if 'batch_results' not in st.session_state:
        st.session_state.batch_results = None
    
    # Render sidebar dan dapatkan halaman aktif
    page = render_sidebar()
    
    # Routing halaman
    if page == "🎯 Prediksi":
        page_prediction()
    elif page == "📊 Analisis Batch":
        page_batch_analysis()
    elif page == "📈 Performa Model":
        page_model_performance()
    elif page == "ℹ️ Tentang":
        page_about()


if __name__ == "__main__":
    main()
