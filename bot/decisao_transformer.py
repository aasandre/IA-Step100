import os
import numpy as np
import joblib
import torch
import torch.nn.functional as F
from transformer_model import TransformerClassifier


class DecisionEngine:
    def __init__(
        self,
        model_path="models/transformer_v2.pt",
        scaler_path="models/scaler_v2.pkl",
        device="cuda",
    ):
        self.device = device

        # ---------- modelo ----------
        self.model = TransformerClassifier()
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"[IA] Modelo carregado.")
        except FileNotFoundError:
            print(f"[IA] {model_path} não encontrado – iniciando com pesos aleatórios.")

        self.model.to(device).eval()

        # ---------- scaler ----------
        if not os.path.isabs(scaler_path):
            scaler_path = os.path.join(os.path.dirname(__file__), scaler_path)
        try:
            self.scaler = joblib.load(scaler_path)
            print(f"[IA] Scaler carregado.")
        except FileNotFoundError:
            from sklearn.preprocessing import StandardScaler

            print("[IA] Scaler não encontrado – usando identidade.")
            self.scaler = StandardScaler()
            self.scaler.mean_ = np.zeros(14)
            self.scaler.scale_ = np.ones(14)

        self.seq_len = 32  # janela usada no treino

    # ---------------------------------------------------------------------
    def decidir(self, sequencia_features):
        if len(sequencia_features) < self.seq_len:
            return "aguardar", 0.0

        # ---------- prepara sequência (32 × 14) ----------
        seq = np.array(sequencia_features[-self.seq_len:])
        seq = self.scaler.transform(seq)  # padroniza (z-score)
        x = (
            torch.tensor(seq, dtype=torch.float32)
            .unsqueeze(0)          # (1, 32, 14)
            .to(self.device)
        )

        with torch.no_grad():
            logits_dir, prob_persist = self.model(x)
            probs_dir = F.softmax(logits_dir, dim=1).squeeze(0).cpu().numpy()
            prob_persist = prob_persist.item()

        p_rise, p_fall, p_equal = probs_dir

        # ---------- regras de entrada ----------
        if p_equal >= 0.25:
            return "skip", 1 - p_equal
        if max(p_rise, p_fall) < 0.4:
            return "skip", max(p_rise, p_fall)
        if prob_persist < 0.5:
            return "skip", prob_persist

        direcao = "rise" if p_rise > p_fall else "fall"
        confianca = max(p_rise, p_fall) * prob_persist * (1 - p_equal)
        return direcao, confianca
