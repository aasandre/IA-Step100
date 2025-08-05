
import torch
import torch.nn as nn
import joblib
import numpy as np
from modelos.transformer_model import TransformerBinaryClassifier

class IADirecaoTransformer:
    def __init__(self, model_path, scaler_path, seq_len=10, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = seq_len

        # Carregar scaler e features
        self.scaler, self.features = joblib.load(scaler_path)

        # Inicializar modelo
        self.model = TransformerBinaryClassifier(input_size=len(self.features)).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def prever_probabilidade(self, df_historico):
        if len(df_historico) < self.seq_len:
            return 0.5  # neutro se histórico insuficiente

        df_input = df_historico[self.features].tail(self.seq_len).copy()
        df_input = self.scaler.transform(df_input)
        tensor_input = torch.tensor([df_input], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            prob = self.model(tensor_input).item()

        return prob

def carregar_ia_direcao():
    return IADirecaoTransformer(
        model_path="bot/modelos/transformer_direcao.pt",
        scaler_path="bot/modelos/scaler_transformer_direcao.pkl"
    )
