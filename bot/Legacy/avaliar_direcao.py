import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# Carregar dados
df = pd.read_csv("bot/dados/dados_treinamento_direcao.csv")
df = df[df["label_direcao"].notnull()]
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

colunas_numericas = df.select_dtypes(include=["number"]).columns
colunas_std_zero = colunas_numericas[df[colunas_numericas].std() == 0].tolist()
df = df.drop(columns=colunas_std_zero)

X = df.select_dtypes(include=["number"]).drop(columns=["label_direcao"]).values
y = df["label_direcao"].values

# Normalizar
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Separar validação
_, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo
class DirecaoNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.sigmoid(self.fc2(x))

# Instanciar e carregar pesos
model = DirecaoNet(input_dim=X.shape[1])
model.load_state_dict(torch.load("bot/modelos/direcao.pt"))
model.eval()

# Avaliar
with torch.no_grad():
    X_tensor = torch.tensor(X_val, dtype=torch.float32)
    outputs = model(X_tensor)
    preds = (outputs.numpy() > 0.5).astype(int).flatten()
    y_true = y_val.astype(int)

acc = accuracy_score(y_true, preds)
cm = confusion_matrix(y_true, preds)

print(f"Acurácia: {acc * 100:.2f}%")
print("Matriz de Confusão:")
print(cm)