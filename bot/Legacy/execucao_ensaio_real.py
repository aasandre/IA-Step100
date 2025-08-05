
import asyncio
import websockets
import json
from datetime import datetime
import os
import sys
from datetime import datetime
from collections import deque
import pandas as pd
from modelos.direcao_lstm import carregar_lstm_direcao
import torch


sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from utils.indicadores import extrair_indicadores
from modelos.transformer_model import carregar_ia_streak
from decisao_transformer import decidir_operacao
from registro_transformer import registrar_dados, carregar_dados
from ia_direcao import carregar_ia_direcao

from utils.arquivos import carregar_json, salvar_json
import subprocess
from utils.arquivos import carregar_config

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Usando dispositivo: {device}")

CONFIG = carregar_config()
TICK_HISTORY = deque(maxlen=50)
ia_streak = None
stake_atual = CONFIG["STAKE_INICIAL"]


TICKS_POR_OPERACAO = CONFIG["DURATION"]

async def send(ws, data):
    await ws.send(json.dumps(data))
    return json.loads(await ws.recv())

async def get_balance(ws):
    response = await send(ws, {"balance": 1, "subscribe": 0})
    return response.get("balance", {}).get("balance", 0.0)

async def authorize(ws):
    return await send(ws, {"authorize": CONFIG["API_TOKEN"]})

async def subscribe_ticks(ws):
    return await send(ws, {"ticks": CONFIG["SYMBOL"], "subscribe": 1})

async def get_ticks(ws):
    while True:
        data = json.loads(await ws.recv())
        if "tick" in data:
            yield float(data["tick"]["quote"])

wins, losses, lucro_total = 0, 0, 0.0


async def get_proposal(ws, direction):
    contract_type = "PUT" if direction == "RISE" else "CALL"
    return await send(ws, {
        "proposal": 1,
        "amount": stake_atual,
        "basis": "stake",
        "contract_type": contract_type,
        "currency": "USD",
        "duration": CONFIG["DURATION"],
        "duration_unit": "t",
        "symbol": CONFIG["SYMBOL"]
    })

async def buy_contract(ws, proposal_id):
    return await send(ws, {"buy": proposal_id, "price": stake_atual})

async def wait_for_result(ws, contract_id):
    await ws.send(json.dumps({"proposal_open_contract": 1, "contract_id": contract_id, "subscribe": 1}))
    while True:
        msg = await ws.recv()
        data = json.loads(msg)
        if "proposal_open_contract" in data and data["proposal_open_contract"].get("is_sold"):
            return data["proposal_open_contract"].get("status"), float(data["proposal_open_contract"].get("profit", 0))

async def simular_operacao(direction, ws):
    ticks_recebidos = []

    await ws.send(json.dumps({"forget_all": "ticks"}))
    await ws.send(json.dumps({"ticks": CONFIG["SYMBOL"], "subscribe": 1}))

    entrada_tick_valido = None
    while entrada_tick_valido is None:
        msg = await ws.recv()
        data = json.loads(msg)
        if "tick" in data and data["tick"]["symbol"] == CONFIG["SYMBOL"]:
            entrada_tick_valido = float(data["tick"]["quote"])
            ticks_recebidos.append(entrada_tick_valido)

    ultimo_tick = entrada_tick_valido
    while len(ticks_recebidos) < 3:
        msg = await ws.recv()
        data = json.loads(msg)
        if "tick" in data and data["tick"]["symbol"] == CONFIG["SYMBOL"]:
            preco = float(data["tick"]["quote"])
            if preco != ultimo_tick:
                ticks_recebidos.append(preco)
                ultimo_tick = preco

    saida = ticks_recebidos[-1]
    resultado = (
        "won" if (direction == "RISE" and saida >= entrada_tick_valido)
        or (direction == "FALL" and saida <= entrada_tick_valido)
        else "lost"
    )

    print(f"[SIMULACAO] Resultado: {resultado} | Direcao: {direction} (entrada: {entrada_tick_valido}, saida: {saida})")
    return resultado


async def executar_bot():
    global wins, losses, lucro_total

    global ia_streak, stake_atual
    print("[BOT] Inicializando...")
    uri = "wss://ws.derivws.com/websockets/v3?app_id=75766"

    async with websockets.connect(uri) as ws:
        await authorize(ws)
        await subscribe_ticks(ws)

        ia_streak = carregar_ia_streak()
        #ia_direcao = carregar_ia_direcao()
        ia_direcao = carregar_lstm_direcao()

        buffer_ticks = []

        async for preco in get_ticks(ws):
            TICK_HISTORY.append(preco)
            buffer_ticks.append(preco)

            if len(TICK_HISTORY) < 30:
                continue

            if len(buffer_ticks) < TICKS_POR_OPERACAO:
                continue

            tick_entrada = buffer_ticks[0]
            tick_saida = buffer_ticks[-1]
            buffer_ticks.clear()

            indicadores = extrair_indicadores(list(TICK_HISTORY))
            if indicadores is None:
                continue

            dados = carregar_dados()
            permitir, confianca = decidir_operacao(dados, ia_streak)



            operacao_simulada = tick_saida > tick_entrada
            resultado = "won" if operacao_simulada else "lost"

            if permitir:
                simulado = False
                print(f"[DECISAO] OPERAR | Confianca: {confianca:.2f}")

                prob_rise = ia_direcao.prever_probabilidade(dados)
                direction = 'RISE' if prob_rise > 0.45 else 'FALL'
                print(f'[PROB] {prob_rise: 2f}')
                
                proposal = await get_proposal(ws, direction)

                if not proposal or 'proposal' not in proposal:
                    print('[ERRO] Proposta invalida.')
                    continue
                buy = await buy_contract(ws, proposal['proposal']['id'])
                if not buy or 'buy' not in buy:
                    print('[ERRO] Compra falhou.')
                    continue
                contract_id = buy['buy']['contract_id']
                status, lucro = await wait_for_result(ws, contract_id)
                resultado = 'won' if status == 'won' else 'lost'
                registrar_dados(indicadores, resultado, stake_atual, lucro, simulado=False, direction=direction)

                
                if resultado == "won":
                    wins += 1
                    stake_atual = CONFIG["STAKE_INICIAL"]
                else:
                    losses += 1
                    if stake_atual >= 20:
                        print("[MARTINGALE] Stake máxima atingida e operação foi loss. Resetando stake.")
                        stake_atual = CONFIG["STAKE_INICIAL"]


                    else:
                        stake_atual = round(min(stake_atual * 2.1, 20), 2)  #40.84 - 6 losses consecutivos
                lucro_total += lucro

                saldo_real = await get_balance(ws)

                # CONTROLE DE RE-TREINAMENTO
                caminho_contador = "bot/contador_operacoes.json"
                contador = carregar_json(caminho_contador)
                contador["total_operacoes"] = contador.get("total_operacoes", 0) + 1
                salvar_json(caminho_contador, contador)

                if contador["total_operacoes"] >= 50:
                    print("[RE-TREINAMENTO] Iniciando re-treinamento automatico...")
                    subprocess.run(["python", "bot/treinar_transformer.py"])
                    subprocess.run(["python", "bot/treinar_direcao_lstm.py"])
                    #ia_direcao = carregar_ia_direcao()
                    ia_direcao = carregar_lstm_direcao()

                    contador["total_operacoes"] = 0
                    salvar_json(caminho_contador, contador)


                print(f"[RESULTADO] Resultado: {resultado} | {direction} | Lucro: {lucro:.2f} | Wins: {wins} | Losses: {losses} | Lucro Total: {lucro_total:.2f} | Saldo Real: {saldo_real:.2f}")         
            else:
                simulado = True
                print(f"[DECISAO] BLOQUEAR | Confianca: {confianca:.2f}")
                prob_rise = ia_direcao.prever_probabilidade(dados)
                direction = 'RISE' if prob_rise > 0.7 else 'FALL'
                resultado = await simular_operacao(direction, ws)


                lucro = round(stake_atual * 0.95, 2) if resultado == "won" else -stake_atual
                


            
                registrar_dados(indicadores, resultado, stake_atual, lucro, simulado=simulado, direction=direction)

import time
import traceback
if __name__ == "__main__":
    tentativas = 0
    while True:
        try:
            print("[BOT] Inicializando...")
            asyncio.run(executar_bot())
        except (websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.InvalidStatusCode,
                ConnectionResetError,
                asyncio.TimeoutError) as e:
            tentativas += 1
            tempo_espera = min(60, tentativas * 5)
            print(f"[RECONEXAO] Erro de conexao: {e} | Recomeçando em {tempo_espera}s")
            time.sleep(tempo_espera)
        except Exception as e:
            print("[ERRO FATAL]")
            traceback.print_exc()
            break
