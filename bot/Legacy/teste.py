import pandas as pd
import numpy as np
import torch
import joblib
from modelos.transformer_model import TransformerBinaryClassifier

# === 1. Carregar os dados ===
df = pd.read_csv("bot/dados/dados_treinamento_v2.csv")

# Garantir que o campo 'simulado' está como inteiro
df["simulado"] = pd.to_numeric(df["simulado"], errors="coerce").fillna(0).astype(int)
df = df[df["simulado"] == 0]

if df.empty:
    print("❗ Nenhum dado real encontrado (simulado == 0). Verifique o CSV.")
    exit()

# === 2. Gerar label para streaks ===
df["streak_lost"] = pd.to_numeric(df["streak_lost"], errors="coerce").fillna(0).astype(int)
df["label_streak"] = df["streak_lost"].apply(lambda x: 1 if x >= 7 else 0)

# === 3. Carregar scaler e input columns ===
scaler, input_cols = joblib.load("bot/modelos/scaler_transformer_streak.pkl")

# Preparar os dados de entrada
df_inputs = df[input_cols].fillna(0)
dados_normalizados = scaler.transform(df_inputs)

# === 4. Criar janelas de sequência para o modelo ===
seq_len = 10
X, y = [], []

for i in range(seq_len, len(dados_normalizados)):
    X.append(dados_normalizados[i - seq_len:i])
    y.append(df["label_streak"].iloc[i])

X = np.array(X).astype(np.float32)
y = np.array(y).astype(int)

if len(X) == 0:
    print("❗ Não há dados suficientes para formar sequências.")
    exit()

# === 5. Carregar o modelo treinado ===
model = TransformerBinaryClassifier(input_size=X.shape[2])
model.load_state_dict(torch.load("bot/modelos/transformer_streak.pt", map_location=torch.device("cpu")))
model.eval()

# === 6. Fazer previsões ===
with torch.no_grad():
    pred = model(torch.tensor(X)).squeeze().numpy()

# === 7. Exibir os 10 casos mais confiantes para streak_lost >= 7 ===
df_pred = pd.DataFrame({"real": y, "confianca": pred})
top_streaks = df_pred[df_pred["real"] == 1].sort_values(by="confianca", ascending=False).head(10)

print("\n Top 10 previsões com maior confiança para streak_lost >= 7:")
print(top_streaks.to_string(index=False))
