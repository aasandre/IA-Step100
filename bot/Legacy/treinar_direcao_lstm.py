import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from modelos.direcao_lstm import DirecaoLSTM
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 10
CAMINHO_CSV = "bot/dados/dados_treinamento_direcao.csv"
MODEL_PATH = "bot/modelos/direcao_lstm.pt"
SCALER_PATH = "bot/modelos/scaler_direcao_lstm.pkl"

# Carregar e limpar dados
df = pd.read_csv(CAMINHO_CSV)
df = df[df["label_direcao"].notnull()]
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

colunas_numericas = df.select_dtypes(include=["number"]).columns.tolist()
colunas_std_zero = [c for c in colunas_numericas if df[c].std() == 0]
df.drop(columns=colunas_std_zero, inplace=True)

X_full = df[colunas_numericas].drop(columns=["label_direcao"]).copy()
y_full = df["label_direcao"].astype(int).copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_full)
features = X_full.columns.tolist()

# Salvar scaler
os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
joblib.dump((scaler, features), SCALER_PATH)

# Criar sequências
def criar_sequencias(X, y, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = criar_sequencias(X_scaled, y_full.values, SEQ_LEN)

# Dividir treino/validação
X_train, X_val, y_train, y_val = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(device)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)

# Modelo
model = DirecaoLSTM(input_size=X_seq.shape[2]).to(device)
loss_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Treinamento
model.train()
for epoch in range(15):
    optimizer.zero_grad()
    output = model(X_train_tensor)
    loss = loss_fn(output, y_train_tensor)
    loss.backward()
    optimizer.step()

# Avaliação
model.eval()
with torch.no_grad():
    preds = model(X_val_tensor).cpu().numpy().flatten()
    preds_bin = (preds > 0.5).astype(int)
    acc = accuracy_score(y_val_tensor.cpu().numpy(), preds_bin)
    cm = confusion_matrix(y_val_tensor.cpu().numpy(), preds_bin)

print(f"Acurácia na validação: {acc * 100:.2f}%")
print("Matriz de confusão:")
print(cm)

# Salvar modelo
torch.save(model.state_dict(), MODEL_PATH)
print("Modelo LSTM salvo com sucesso.")
