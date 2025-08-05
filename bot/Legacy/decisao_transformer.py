
from registro_transformer import carregar_dados

def decidir_operacao(df, ia_streak):
    if ia_streak is None or len(df) < ia_streak.seq_len:
        return False, 0.0
    try:
        confianca = ia_streak.prever_prob(df)
        permitir = confianca < 0.55
        return permitir, confianca
    except Exception as e:
        print(f"[ERRO DECISAO TRANSFORMER] {e}")
        return False, 0.0
