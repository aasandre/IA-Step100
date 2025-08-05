import os
from datetime import datetime
import numpy as np
import pandas as pd
from utils.indicadores import extrair_indicadores

# ---------------------------------------------------------------------------
# Caminhos ABSOLUTOS – independentes de onde o script é executado
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))          # .../bot
DATA_DIR   = os.path.join(BASE_DIR, "dados")                     # .../bot/dados
os.makedirs(DATA_DIR, exist_ok=True)                             # cria se não existir

CAMINHO_CSV        = os.path.join(DATA_DIR, "dados_transformer_v2.csv")
CAMINHO_DIRECAO    = os.path.join(DATA_DIR, "dados_treinamento_direcao.csv")
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------------
def _inicializar_df() -> pd.DataFrame:
    """Lê o CSV existente ou devolve DataFrame vazio. Se estiver corrompido, cria novo."""
    if os.path.exists(CAMINHO_CSV):
        try:
            return pd.read_csv(CAMINHO_CSV).fillna(0)
        except pd.errors.ParserError:
            print("[ERRO] CSV corrompido. Criando novo arquivo e salvando o antigo como backup.")
            backup_path = CAMINHO_CSV.replace(".csv", "_backup.csv")
            os.rename(CAMINHO_CSV, backup_path)
    return pd.DataFrame()

def _calcular_novas_features(df_antigo: pd.DataFrame):
    """Gera features de sequência de resultados (últimos 5)."""
    if "resultado" not in df_antigo.columns:
        return [0, 0, 0, 0, 0]

    resultados = (
        df_antigo["resultado"]
        .map({"won": 1, "lost": 0})
        .fillna(0)
        .astype(int)
        .tolist()
    )
    return [resultados[-i] if i <= len(resultados) else 0 for i in range(5, 0, -1)]

# ---------------------------------------------------------------------------
# Função principal: registrar linha no CSV
# ---------------------------------------------------------------------------
def registrar_dados(
    indicadores,           # pd.Series ou dict com os indicadores
    resultado: str,        # "won" | "lost"
    stake_atual: float,
    lucro_acumulado: float,
    simulado: bool = False,
    direction: str | None = None  # "RISE" | "FALL"
):
    df_antigo = _inicializar_df()

    if not isinstance(indicadores, pd.Series):
        indicadores = pd.Series(indicadores)

    nova = indicadores.to_frame().T.copy()
    nova["resultado"] = resultado
    nova["simulado"]  = int(simulado)

    streak = 0
    if "resultado" in df_antigo.columns:
        for r in reversed(df_antigo["resultado"].tolist()):
            if r == "lost":
                streak += 1
            else:
                break
    if resultado == "lost":
        streak += 1

    nova["streak_lost"]     = streak
    nova["stake_atual"]     = stake_atual
    nova["lucro_acumulado"] = lucro_acumulado

    agora = datetime.now()
    nova["horario_decimal"] = agora.hour + agora.minute / 60 + agora.second / 3600
    nova["minuto"]          = agora.minute
    nova["segundo"]         = agora.second

    nova["peso_treinamento"] = (
        3.0 if simulado and resultado == "won"
        else 0.5 if simulado
        else 1.0
    )

    for i, v in enumerate(_calcular_novas_features(df_antigo), start=1):
        nova[f"resultado_seq_{i}"] = v

    # ----------- Grava no CSV principal -----------
    nova.to_csv(
        CAMINHO_CSV,
        mode="a",
        index=False,
        header=not os.path.exists(CAMINHO_CSV)
    )

    # ----------- Opcional: CSV para IA de direção -----------
    if direction is not None:
        nova_dir = nova.copy()

        delta_minimo = 0.15
        preco_entrada = indicadores.get("preco_entrada", 0)
        preco_saida   = indicadores.get("preco_saida",   0)
        diferenca     = abs(preco_saida - preco_entrada)

        if diferenca < delta_minimo:
            nova_dir["label_direcao"] = np.nan
        else:
            acerto = (
                (resultado == "won"  and direction == "RISE") or
                (resultado == "lost" and direction == "FALL")
            )
            nova_dir["label_direcao"] = 1 if acerto else 0

        nova_dir.to_csv(
            CAMINHO_DIRECAO,
            mode="a",
            index=False,
            header=not os.path.exists(CAMINHO_DIRECAO)
        )

def carregar_dados() -> pd.DataFrame:
    return _inicializar_df()
