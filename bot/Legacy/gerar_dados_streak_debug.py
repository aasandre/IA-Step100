
import pandas as pd
import numpy as np
from datetime import datetime
import random
from utils.indicadores import extrair_indicadores

CAMINHO_CSV = "bot/dados/dados_treinamento_v2.csv"

def gerar_linha_simulada(streak_lost, resultado, simulado=True):
    indicadores_mock = {
        "close": np.random.uniform(9000, 9100),
        "high": np.random.uniform(9100, 9200),
        "low": np.random.uniform(8900, 9000),
        "ema_3": np.random.random(),
        "ema_5": np.random.random(),
        "macd": np.random.random(),
        "macd_signal": np.random.random(),
        "rsi_6": np.random.random(),
        "var": np.random.random(),
        "atr_3": np.random.random(),
        "preco_norm": np.random.random(),
        "delta_1": np.random.random(),
        "delta_2": np.random.random(),
        "mom_3": np.random.random(),
        "ret_3": np.random.random(),
        "equals_1": random.randint(0, 1),
        "equals_2": random.randint(0, 1)
    }

    nova = pd.DataFrame([indicadores_mock])
    nova["resultado"] = resultado
    nova["simulado"] = simulado
    nova["streak_lost"] = streak_lost
    nova["stake_atual"] = round(10 * (2.1 ** min(streak_lost, 4)), 2)
    nova["lucro_acumulado"] = -nova["stake_atual"].values[0] * streak_lost
    nova["horario_decimal"] = datetime.now().hour + datetime.now().minute / 60 + datetime.now().second / 3600
    nova["minuto"] = datetime.now().minute
    nova["segundo"] = datetime.now().second
    nova["peso_treinamento"] = 3.0 if resultado == "won" else 1.0

    for i in range(1, 6):
        nova[f"resultado_seq_{i}"] = random.randint(0, 1)

    return nova

def gerar_streaks(desejadas=100, extras=400):
    df = pd.read_csv(CAMINHO_CSV).fillna(0) if os.path.exists(CAMINHO_CSV) else pd.DataFrame()

    for _ in range(desejadas):
        df = pd.concat([df, gerar_linha_simulada(7, "lost")], ignore_index=True)
    for _ in range(extras):
        streak = random.randint(0, 6)
        resultado = "won" if random.random() > 0.5 else "lost"
        df = pd.concat([df, gerar_linha_simulada(streak, resultado)], ignore_index=True)

    df.to_csv(CAMINHO_CSV, index=False)
    print(f"[OK] {desejadas} linhas com streak >= 7 e {extras} linhas aleatórias adicionadas.")

if __name__ == "__main__":
    import os
    gerar_streaks()
