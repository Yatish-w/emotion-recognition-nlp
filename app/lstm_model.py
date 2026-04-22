import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM with additive attention for multi-label emotion classification."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, pad_idx, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb     = self.dropout(self.embedding(x))             # (B, T, E)
        out, _  = self.lstm(emb)                              # (B, T, H*2)
        scores  = self.attn(out).squeeze(-1)                  # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        context = (out * weights).sum(dim=1)                  # (B, H*2)
        return self.fc(self.dropout(context))                 # (B, num_classes)


class CNNLSTMClassifier(nn.Module):
    """CNN trigram extractor → BiLSTM → additive attention for multi-label emotion classification."""

    def __init__(self, vocab_size, embed_dim, num_filters, hidden_dim, num_layers, num_classes, pad_idx, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        # kernel_size=3 + padding=1 preserves sequence length T
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(
            num_filters, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb     = self.dropout(self.embedding(x))             # (B, T, E)
        cnn_out = torch.relu(self.conv(emb.permute(0, 2, 1))) # (B, F, T)
        lstm_in = self.dropout(cnn_out.permute(0, 2, 1))      # (B, T, F)
        out, _  = self.lstm(lstm_in)                          # (B, T, H*2)
        scores  = self.attn(out).squeeze(-1)                  # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        context = (out * weights).sum(dim=1)                  # (B, H*2)
        return self.fc(self.dropout(context))                 # (B, num_classes)
