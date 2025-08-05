
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import joblib
from modelos.transformer_model import TransformerBinaryClassifier

# === 1. Carregar dados ===
df = pd.read_csv("bot/dados/dados_treinamento_v2.csv")
df["simulado"] = pd.to_numeric(df["simulado"], errors="coerce").fillna(0).astype(int)
df = df[df["simulado"] == 0].reset_index(drop=True)
df["streak_lost"] = pd.to_numeric(df["streak_lost"], errors="coerce").fillna(0).astype(int)
df["label_streak"] = df["streak_lost"].apply(lambda x: 1 if x >= 7 else 0)

# === 2. Reforçar label_streak = 1 ===
df_1 = df[df["label_streak"] == 1]
df_0 = df[df["label_streak"] == 0]
mult = max(1, len(df_0) // len(df_1))
df_1_oversampled = pd.concat([df_1]*mult, ignore_index=True)
df_bal = pd.concat([df_0, df_1_oversampled]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"[INFO] Dataset balanceado: {df_bal['label_streak'].value_counts().to_dict()}")

# === 3. Normalizar ===
input_cols = [col for col in df_bal.columns if col not in ['label_streak', 'resultado', 'simulado']]
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_bal = df_bal.copy()
df_bal[input_cols] = df_bal[input_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
df_bal[input_cols] = scaler.fit_transform(df_bal[input_cols])
joblib.dump((scaler, input_cols), "bot/modelos/scaler_transformer_streak.pkl")

# === 4. Criar sequências ===
seq_len = 10
X, y = [], []
dados = df_bal[input_cols].values
labels = df_bal["label_streak"].values

for i in range(seq_len, len(dados)):
    X.append(dados[i-seq_len:i])
    y.append(labels[i])

X = np.array(X).astype(np.float32)
y = np.array(y).astype(int)

# === 5. Dividir treino/validação ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)), batch_size=64)

# === 6. Treinar ===
model = TransformerBinaryClassifier(input_size=X.shape[2])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.BCELoss()

best_val_loss = float('inf')
patience, wait = 3, 0

for epoch in range(50):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb).squeeze()

        # DEBUG: imprima apenas na primeira iteração
        #print("Predição (primeiro batch):", pred[:5].detach().numpy())
        

        loss = loss_fn(pred, yb.float())
        loss.backward()
        optimizer.step()


    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            #print("Entradas (antes do modelo):", xb[0][:5])
            pred = model(xb).squeeze()
            #print("Predição:", pred[:5].detach().numpy())
            #exit()

            val_loss += loss_fn(pred, yb.float()).item()

    val_loss /= len(val_loader)
    #print(f"Epoch {epoch+1} | Val Loss: {val_loss:.5f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        wait = 0
        torch.save(model.state_dict(), "bot/modelos/transformer_streak.pt")
        print(" Modelo salvo.")
    else:
        wait += 1
        if wait >= patience:
            print(" Early stopping.")
            break
