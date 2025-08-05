
import json

def carregar_config(path='bot/config.json'):
    with open(path, 'r') as f:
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
