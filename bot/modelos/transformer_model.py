import torch
import torch.nn as nn
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TransformerBinaryClassifier(nn.Module):
    def __init__(self, input_size, emb_size=64, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Linear(input_size, emb_size)
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb_size, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(emb_size, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer_encoder(x)
        x = x[:, -1, :]
        #print("Saída pós-transformer:", x[0][:5])
        x = self.fc(x)
        return torch.sigmoid(x)



class IAStreakTransformer:
    def __init__(self, input_cols, seq_len=10):
        self.input_cols = input_cols
        self.seq_len = seq_len
        self.scaler = StandardScaler()
        self.model = TransformerBinaryClassifier(input_size=len(input_cols))
        self.treinou = False

    def preparar_sequencias(self, df):
        df = df.fillna(0).reset_index(drop=True)
        df_scaled = self.scaler.transform(df[self.input_cols])
        X = []
        for i in range(self.seq_len, len(df_scaled)):
            X.append(df_scaled[i - self.seq_len:i])
        X = torch.tensor(np.array(X), dtype=torch.float32)
        return X

    def prever_prob(self, df):
        if len(df) < self.seq_len:
            return 0.0
        df = df.fillna(0).reset_index(drop=True)
        df_scaled = self.scaler.transform(df[self.input_cols])
        seq = df_scaled[-self.seq_len:]
        X_tensor = torch.tensor([seq], dtype=torch.float32).to(device)
        self.model.eval()
        with torch.no_grad():
            return self.model(X_tensor).item()

def carregar_ia_streak():
    modelo_path = "bot/modelos/transformer_streak.pt"
    scaler_path = "bot/modelos/scaler_transformer_streak.pkl"
    if not os.path.exists(modelo_path) or not os.path.exists(scaler_path):
        print("[IA] Modelo Transformer não encontrado.")
        return None

    scaler, features = joblib.load(scaler_path)
    ia = IAStreakTransformer(features)
    ia.scaler = scaler
    ia.model.load_state_dict(torch.load(modelo_path, map_location=device))
    ia.model.to(device)
    ia.model.eval()
    return ia