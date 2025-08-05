import torch
import torch.nn as nn
import joblib
import numpy as np


class DirecaoLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return self.sigmoid(out)

class IADirecaoLSTM:
    def __init__(self, model_path, scaler_path, seq_len=10, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = seq_len
        self.scaler, self.features = joblib.load(scaler_path)

        self.model = DirecaoLSTM(input_size=len(self.features)).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def prever_probabilidade(self, df_historico):
        if len(df_historico) < self.seq_len:
            return 0.5

        df_input = df_historico[self.features].tail(self.seq_len).copy()
        df_input = self.scaler.transform(df_input)
        tensor_input = torch.tensor([df_input], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            prob = self.model(tensor_input).item()
        return prob

def carregar_lstm_direcao():
    return IADirecaoLSTM(
        model_path="bot/modelos/direcao_lstm.pt",
        scaler_path="bot/modelos/scaler_direcao_lstm.pkl"
    )