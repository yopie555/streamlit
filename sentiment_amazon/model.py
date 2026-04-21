"""
model.py - Arsitektur Model LSTM dan GRU untuk Sentiment Analysis

File ini berisi definisi arsitektur neural network untuk analisis sentimen
menggunakan LSTM (Long Short-Term Memory) dan GRU (Gated Recurrent Unit).
Kedua model menggunakan bidirectional RNN dengan 2 layer.
"""

import torch
import torch.nn as nn


class LSTMSentiment(nn.Module):
    """
    Model LSTM Bidirectional untuk klasifikasi sentimen.
    
    Arsitektur:
        Input → Embedding → BiLSTM (2 layer) → Dropout → FC → ReLU → FC → Output (3 kelas)
    
    Args:
        vocab_size (int): Ukuran vocabulary
        embed_dim (int): Dimensi embedding (default: 128)
        hidden_dim (int): Dimensi hidden state LSTM (default: 256)
        output_dim (int): Jumlah kelas output (default: 3)
        n_layers (int): Jumlah layer LSTM (default: 2)
        dropout (float): Dropout rate (default: 0.3)
        pad_idx (int): Index token padding (default: 0)
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=3,
                 n_layers=2, dropout=0.3, pad_idx=0):
        super(LSTMSentiment, self).__init__()
        
        # Layer Embedding: mengubah index kata menjadi vektor dense
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        
        # LSTM Bidirectional: memproses sekuens dari 2 arah
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        
        # Dropout layer untuk regularisasi
        self.dropout = nn.Dropout(dropout)
        
        # Fully Connected layers
        # hidden_dim * 2 karena bidirectional (forward + backward)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, output_dim)
    
    def forward(self, text):
        """
        Forward pass model LSTM.
        
        Args:
            text (torch.Tensor): Tensor input berisi index kata, shape (batch_size, seq_len)
        
        Returns:
            torch.Tensor: Logits untuk setiap kelas, shape (batch_size, output_dim)
        """
        # Embedding: (batch_size, seq_len) → (batch_size, seq_len, embed_dim)
        embedded = self.embedding(text)
        embedded = self.dropout(embedded)
        
        # LSTM: (batch_size, seq_len, embed_dim) → (batch_size, seq_len, hidden_dim*2)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Ambil hidden state terakhir dari kedua arah
        # hidden shape: (n_layers*2, batch_size, hidden_dim)
        # Gabungkan forward dan backward hidden state dari layer terakhir
        hidden_forward = hidden[-2, :, :]   # Forward direction layer terakhir
        hidden_backward = hidden[-1, :, :]  # Backward direction layer terakhir
        hidden_concat = torch.cat((hidden_forward, hidden_backward), dim=1)
        # hidden_concat shape: (batch_size, hidden_dim*2)
        
        # Fully connected layers
        output = self.dropout(hidden_concat)
        output = self.fc1(output)
        output = self.relu(output)
        output = self.dropout(output)
        output = self.fc2(output)
        
        return output


class GRUSentiment(nn.Module):
    """
    Model GRU Bidirectional untuk klasifikasi sentimen.
    
    Arsitektur:
        Input → Embedding → BiGRU (2 layer) → Dropout → FC → ReLU → FC → Output (3 kelas)
    
    Args:
        vocab_size (int): Ukuran vocabulary
        embed_dim (int): Dimensi embedding (default: 128)
        hidden_dim (int): Dimensi hidden state GRU (default: 256)
        output_dim (int): Jumlah kelas output (default: 3)
        n_layers (int): Jumlah layer GRU (default: 2)
        dropout (float): Dropout rate (default: 0.3)
        pad_idx (int): Index token padding (default: 0)
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=3,
                 n_layers=2, dropout=0.3, pad_idx=0):
        super(GRUSentiment, self).__init__()
        
        # Layer Embedding: mengubah index kata menjadi vektor dense
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        
        # GRU Bidirectional: memproses sekuens dari 2 arah
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        
        # Dropout layer untuk regularisasi
        self.dropout = nn.Dropout(dropout)
        
        # Fully Connected layers
        # hidden_dim * 2 karena bidirectional (forward + backward)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, output_dim)
    
    def forward(self, text):
        """
        Forward pass model GRU.
        
        Args:
            text (torch.Tensor): Tensor input berisi index kata, shape (batch_size, seq_len)
        
        Returns:
            torch.Tensor: Logits untuk setiap kelas, shape (batch_size, output_dim)
        """
        # Embedding: (batch_size, seq_len) → (batch_size, seq_len, embed_dim)
        embedded = self.embedding(text)
        embedded = self.dropout(embedded)
        
        # GRU: (batch_size, seq_len, embed_dim) → (batch_size, seq_len, hidden_dim*2)
        gru_out, hidden = self.gru(embedded)
        
        # Ambil hidden state terakhir dari kedua arah
        # hidden shape: (n_layers*2, batch_size, hidden_dim)
        # Gabungkan forward dan backward hidden state dari layer terakhir
        hidden_forward = hidden[-2, :, :]   # Forward direction layer terakhir
        hidden_backward = hidden[-1, :, :]  # Backward direction layer terakhir
        hidden_concat = torch.cat((hidden_forward, hidden_backward), dim=1)
        # hidden_concat shape: (batch_size, hidden_dim*2)
        
        # Fully connected layers
        output = self.dropout(hidden_concat)
        output = self.fc1(output)
        output = self.relu(output)
        output = self.dropout(output)
        output = self.fc2(output)
        
        return output


def count_parameters(model):
    """
    Menghitung jumlah parameter yang bisa ditraining dalam model.
    
    Args:
        model (nn.Module): Model PyTorch
    
    Returns:
        int: Jumlah parameter trainable
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model(model_type, vocab_size, **kwargs):
    """
    Factory function untuk membuat model berdasarkan tipe.
    
    Args:
        model_type (str): Tipe model ('lstm' atau 'gru')
        vocab_size (int): Ukuran vocabulary
        **kwargs: Argumen tambahan untuk model
    
    Returns:
        nn.Module: Model yang sudah diinisialisasi
    
    Raises:
        ValueError: Jika model_type tidak valid
    """
    if model_type.lower() == 'lstm':
        return LSTMSentiment(vocab_size, **kwargs)
    elif model_type.lower() == 'gru':
        return GRUSentiment(vocab_size, **kwargs)
    else:
        raise ValueError(f"Model type '{model_type}' tidak dikenali. Gunakan 'lstm' atau 'gru'.")
