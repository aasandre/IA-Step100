
import torch
import torch.nn as nn

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim=14, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model

        self.embedding = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Saídas
        self.head_direction = nn.Linear(d_model, 3)  # [rise, fall, equal]
        self.head_persist = nn.Linear(d_model, 1)    # probabilidade de persistência

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        x = self.embedding(x)  # (B, S, d_model)
        x = self.transformer_encoder(x)  # (B, S, d_model)
        x_last = x[:, -1, :]  # pega apenas o último passo da sequência

        out_dir = self.head_direction(x_last)  # logits (B, 3)
        out_persist = torch.sigmoid(self.head_persist(x_last))  # (B, 1)

        return out_dir, out_persist
