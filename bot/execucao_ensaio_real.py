import asyncio
import json
import os
import sys
import time
import traceback
import warnings
import subprocess
from collections import deque
from datetime import datetime

import torch
import websockets

# ---------------------------------------------------------------------------
# Ajustes de PATHs locais
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)

# ---------------------------------------------------------------------------
# Imports do projeto
# ---------------------------------------------------------------------------
from utils.arquivos import carregar_json, salvar_json, carregar_config
from utils.features import FeatureExtractor
from decisao_transformer import DecisionEngine
from registro_transformer import registrar_dados

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Dispositivo em uso: {device}")

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
CONFIG = carregar_config()
if not CONFIG.get("USE_NOVA_IA", True):
    raise RuntimeError(
        "Defina USE_NOVA_IA=true no config.json — este bot só funciona com a nova IA."
    )

TICK_HISTORY      = deque(maxlen=50)
TICKS_POR_JANELA  = CONFIG["DURATION"]           # sempre 3 (t, t+1, t+3)
STAKE_INICIAL     = CONFIG["STAKE_INICIAL"]
MARTINGALE        = CONFIG["MARTINGALE"]
MAX_STAKE         = CONFIG["MAX_STAKE"]

# ---------------------------------------------------------------------------
# IA e Extrator de features
# ---------------------------------------------------------------------------
feature_extractor = FeatureExtractor()
engine = DecisionEngine(os.path.join(ROOT_DIR, "models", "transformer_v2.pt"),
                        device=device)

# ---------------------------------------------------------------------------
# Funções utilitárias de WebSocket
# ---------------------------------------------------------------------------
async def ws_send(ws, payload: dict):
    await ws.send(json.dumps(payload))
    return json.loads(await ws.recv())

async def ws_authorize(ws):
    return await ws_send(ws, {"authorize": CONFIG["API_TOKEN"]})

async def ws_subscribe_ticks(ws):
    return await ws_send(ws, {"ticks": CONFIG["SYMBOL"], "subscribe": 1})

async def ws_get_ticks(ws):
    while True:
        data = json.loads(await ws.recv())
        if "tick" in data:
            yield float(data["tick"]["quote"])

async def ws_get_balance(ws):
    data = await ws_send(ws, {"balance": 1, "subscribe": 0})
    return data.get("balance", {}).get("balance", 0.0)

# ---------------------------------------------------------------------------
# Propostas e compra de contrato
# ---------------------------------------------------------------------------
async def ws_proposal(ws, direction: str, stake: float):
    contract_type = "CALL" if direction == "RISE" else "PUT"
    return await ws_send(
        ws,
        {
            "proposal":      1,
            "amount":        stake,
            "basis":         "stake",
            "contract_type": contract_type,
            "currency":      "USD",
            "duration":      CONFIG["DURATION"],
            "duration_unit": "t",
            "symbol":        CONFIG["SYMBOL"],
        },
    )

async def ws_buy(ws, proposal_id: str, stake: float):
    return await ws_send(ws, {"buy": proposal_id, "price": stake})

async def ws_wait_result(ws, contract_id: str):
    await ws_send(
        ws,
        {"proposal_open_contract": 1, "contract_id": contract_id, "subscribe": 1},
    )
    while True:
        data = json.loads(await ws.recv())
        poc = data.get("proposal_open_contract")
        if poc and poc.get("is_sold"):
            return poc.get("status"), float(poc.get("profit", 0))

# ---------------------------------------------------------------------------
# Simulação de operação (quando IA bloqueia)
# ---------------------------------------------------------------------------
async def simular_operacao(direction: str, ws):
    """Replica a lógica de 2-ticks sem abrir ordem real (para fins de logging)."""
    ticks = []
    await ws_send(ws, {"forget_all": "ticks"})
    await ws_send(ws, {"ticks": CONFIG["SYMBOL"], "subscribe": 1})

    while len(ticks) < 3:  # precisamos de entrada + 2 ticks
        data = json.loads(await ws.recv())
        if "tick" in data and data["tick"]["symbol"] == CONFIG["SYMBOL"]:
            price = float(data["tick"]["quote"])
            if not ticks or price != ticks[-1]:
                ticks.append(price)

    entrada, _, saida = ticks
    won = (direction == "RISE" and saida > entrada) or (
        direction == "FALL" and saida < entrada
    )
    resultado = "won" if won else "lost"
    print(f"[SIM] resultado: {resultado} | dir: {direction} | entrada: {entrada} saida: {saida}")
    return resultado

# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------
async def executar_bot():
    stake_atual = STAKE_INICIAL
    wins = losses = 0
    lucro_total = 0.0

    uri = "wss://ws.derivws.com/websockets/v3?app_id=75766"
    print("[BOT] Conectando ao WebSocket...")

    async with websockets.connect(uri) as ws:
        await ws_authorize(ws)
        await ws_subscribe_ticks(ws)

        buffer_ticks = []                                  # coleta 3 ticks
        seq_buffer   = deque(maxlen=feature_extractor.window)  # sequência p/ IA

        async for preco in ws_get_ticks(ws):
            # ------------------------------------------------ tick recebido
            TICK_HISTORY.append(preco)

            feat_dict = feature_extractor.update(preco)
            if feat_dict:                                  # só após ter >=8 ticks
                seq_buffer.append(list(feat_dict.values()))

            buffer_ticks.append(preco)
            if len(buffer_ticks) < TICKS_POR_JANELA or len(seq_buffer) < feature_extractor.window:
                continue

            # ---- janela fechada (3 ticks) -------------------------------
            tick_entrada, tick_saida = buffer_ticks[0], buffer_ticks[-1]
            buffer_ticks.clear()

            # Rótulos
            diff = tick_saida - tick_entrada
            if diff == 0:
                rotulo_dir = 2  # equal
            elif diff > 0:
                rotulo_dir = 0  # rise
            else:
                rotulo_dir = 1  # fall

            # Persistência: mantém a direção do 1º tick após decisão?
            primeira_direcao = 1 if tick_entrada - TICK_HISTORY[-4] > 0 else -1
            persist = int((diff > 0 and primeira_direcao == 1) or (diff < 0 and primeira_direcao == -1))

            # ---------------- features + metadados ----------------------
            indicadores = dict(feat_dict)  # últimas 13 features
            indicadores["preco_entrada"]          = tick_entrada
            indicadores["preco_saida"]            = tick_saida
            indicadores["rotulo_direcao"]         = rotulo_dir
            indicadores["rotulo_persistencia"]    = persist

            # ---------------- decisão da IA -----------------------------
            seq_features = list(seq_buffer)
            direcao, confianca = engine.decidir(seq_features)
            permitir = direcao in {"rise", "fall"}
            direction_api = "RISE" if direcao == "rise" else "FALL"

            # ---------------- operação real ou simulada -----------------
            simulado_op = False
            if permitir:
                print(f"[IA] Operar | dir: {direction_api} | conf: {confianca:.2f}")
                prop = await ws_proposal(ws, direction_api, stake_atual)
                if not prop or "proposal" not in prop:
                    print("[ERRO] proposta invalida"); continue
                buy = await ws_buy(ws, prop["proposal"]["id"], stake_atual)
                if not buy or "buy" not in buy:
                    print("[ERRO] compra falhou"); continue
                status, lucro = await ws_wait_result(ws, buy["buy"]["contract_id"])
                resultado = "won" if status == "won" else "lost"
            else:
                simulado_op = True
                print(f"[IA] Bloqueado | conf: {confianca:.2f}")
                resultado = await simular_operacao(direction_api, ws)
                lucro = stake_atual * 0.95 if resultado == "won" else -stake_atual

            registrar_dados(indicadores, resultado, stake_atual, lucro,
                            simulado=simulado_op, direction=direction_api)

            # --------------- gestão de stake e estatísticas -------------------
            if not simulado_op:                       # ← SOMENTE operações reais
                # ---- Martingale ----
                if resultado == "won":
                    stake_atual = STAKE_INICIAL
                    wins += 1
                else:
                    stake_atual = (
                        round(min(stake_atual * MARTINGALE, MAX_STAKE), 2)
                        if stake_atual < MAX_STAKE
                        else STAKE_INICIAL
                    )
                    losses += 1

                # ---- Estatísticas financeiras ----
                lucro_total += lucro

                # ---- Contador para re-treino ----
                contador_path = os.path.join(ROOT_DIR, "contador_operacoes.json")
                contador = carregar_json(contador_path)
                contador["total_operacoes"] = contador.get("total_operacoes", 0) + 1
                salvar_json(contador_path, contador)

                # Dispara re-treino se necessário
                if contador["total_operacoes"] >= 30:
                    print("[RETRAIN] disparando novo treino …")
                    subprocess.run([sys.executable,
                                    os.path.join(ROOT_DIR, "train_transformer.py")],
                                check=True)
                    contador["total_operacoes"] = 0
                    salvar_json(contador_path, contador)
            else:
                # Operação simulada — NADA altera stake, wins/losses, lucro_total ou contador
                pass

            # --------------- Log sempre visível ----------------
            saldo = await ws_get_balance(ws)
            print(f"[RES] {resultado} | Dir: {direction_api} "
                f"Lucro: {lucro:.2f} Wins: {wins} Losses: {losses} "
                f"Lucro Total: {lucro_total:.2f} Saldo: {saldo:.2f}")

# ---------------------------------------------------------------------------
# Execução resiliente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tentativas = 0
    while True:
        try:
            asyncio.run(executar_bot())
        except (
            websockets.exceptions.ConnectionClosedError,
            websockets.exceptions.InvalidStatusCode,
            ConnectionResetError,
            asyncio.TimeoutError,
        ) as e:
            tentativas += 1
            wait = min(60, 5 * tentativas)
            print(f"[RECON] erro: {e} | tentando novamente em {wait}s …")
            time.sleep(wait)
        except Exception:
            print("[FATAL]")
            traceback.print_exc()
            break
