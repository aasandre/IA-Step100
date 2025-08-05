import os
import json

def carregar_config(path: str | None = None):
    if path is None:
        # diretório deste arquivo utils/arquivos.py
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # <base_dir>/..   ==  pasta bot/
        cand = os.path.join(base_dir, "..", "config.json")
        path = os.path.normpath(cand)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


import json
import os

def carregar_json(caminho):
    if os.path.exists(caminho):
        with open(caminho, "r") as f:
            return json.load(f)
    return {}

def salvar_json(caminho, dados):
    with open(caminho, "w") as f:
        json.dump(dados, f, indent=4)
