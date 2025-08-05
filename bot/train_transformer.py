import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformer_model import TransformerClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------------------------------------------------------------------
# Configurações principais
# ---------------------------------------------------------------------------
SEQ_LEN   = 32
BATCH     = 64
EPOCHS    = 20
LR        = 1e-4
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Caminhos ABSOLUTOS
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))           # .../bot
DATA_DIR = os.path.join(BASE_DIR, "dados")
CSV_FILE = os.path.join(DATA_DIR, "dados_transformer_v2.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
PT_PATH = os.path.join(MODEL_DIR, "transformer_v2.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_v2.pkl")
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TickDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.seq_len = SEQ_LEN
        self.feature_cols = [
            col for col in df.columns
            if col.startswith((
                "tick_", "ema_", "rsi_", "percent_b",
                "dir_run_", "cum_diff", "pct_up",
                "time_since", "flip_", "std_"
            ))
        ]
        self.X = df[self.feature_cols].values.astype(np.float32)
        self.y_dir   = df["rotulo_direcao"].values.astype(np.int64)
        self.y_pers  = df["rotulo_persistencia"].values.astype(np.float32)

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        x_seq = self.X[idx: idx + self.seq_len]
        y_dir = self.y_dir[idx + self.seq_len - 1]
        y_pers = self.y_pers[idx + self.seq_len - 1]
        return x_seq, y_dir, y_pers

# ---------------------------------------------------------------------------
# Função de treino
# ---------------------------------------------------------------------------
def train_model(df: pd.DataFrame):
    # Padronização com z-score
    feature_cols = [c for c in df.columns if c.startswith((
        "tick_", "ema_", "rsi_", "percent_b",
        "dir_run_", "cum_diff", "pct_up",
        "time_since", "flip_", "std_"
    ))]

    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    joblib.dump(scaler, SCALER_PATH)
    print(f"[OK] Scaler salvo.")

    dataset = TickDataset(df)
    loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True)

    model = TransformerClassifier().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=LR)
    loss_dir   = nn.CrossEntropyLoss()
    #loss_pers  = nn.BCELoss()
    loss_pers = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]).to(DEVICE))


    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for x, y_dir, y_pers in loader:
            x      = x.to(DEVICE)
            y_dir  = y_dir.to(DEVICE)
            y_pers = y_pers.to(DEVICE).unsqueeze(1)

            opt.zero_grad()
            out_dir, out_pers = model(x)
            l1 = loss_dir(out_dir, y_dir)
            l2 = loss_pers(out_pers, y_pers)
            loss = l1 + 0.5 * l2
            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        #print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss/len(loader):.4f}")

    torch.save(model.state_dict(), PT_PATH)
    print(f"[OK] Modelo salvo.")

# ---------------------------------------------------------------------------
# Execução principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {CSV_FILE}")

    df = pd.read_csv(CSV_FILE).dropna().reset_index(drop=True)
    if df.shape[0] < SEQ_LEN + 100:
        raise ValueError(
            f"Apenas {df.shape[0]} linhas de dados — colete mais amostras antes de treinar."
        )

    print(f"[INFO] Treinando com {df.shape[0]} linhas...")
    train_model(df)
