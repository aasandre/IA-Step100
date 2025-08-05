import numpy as np
from collections import deque

class FeatureExtractor:
    """Calcula 13 features otimizadas para a IA Transformer.

    - Mantém janelas de tamanho fixo usando `deque` (O(1)).
    - Converte as filas para `list` **uma única vez** na extração para permitir fatiamento.
    """

    def __init__(self, window: int = 32):
        self.window = window
        self.ticks: deque[float] = deque(maxlen=window)
        self.diffs: deque[float] = deque(maxlen=window)
        self.directions: deque[int] = deque(maxlen=window)

        self.last_flip_index: int = -1
        self.current_run_len: int = 0
        self.prev_direction: int | None = None
        self.tick_counter: int = 0

    # ---------------------------------------------------------------------
    # Atualização a cada novo preço
    # ---------------------------------------------------------------------
    def update(self, price: float):
        if self.ticks:
            diff = price - self.ticks[-1]
            direction = int(np.sign(diff))
        else:
            diff = 0.0
            direction = 0

        self.ticks.append(price)
        self.diffs.append(diff)
        self.directions.append(direction)

        # run‑length da direção
        if direction == self.prev_direction:
            self.current_run_len += 1
        else:
            self.current_run_len = 1
            self.last_flip_index = self.tick_counter
        self.prev_direction = direction

        self.tick_counter += 1
        return self.extract_features()

    # ---------------------------------------------------------------------
    # Feature engineering (retorna dict ou None se janela insuficiente)
    # ---------------------------------------------------------------------
    def extract_features(self):
        if len(self.ticks) < 8:  # garante fatias mínimas
            return None

        # Converte os deques para listas para permitir slicing
        tick_list = list(self.ticks)
        diff_list = list(self.diffs)
        dir_list  = list(self.directions)

        # --- Indicadores rápidos -------------------------------------------------
        ema_1 = np.mean(tick_list[-1:])
        ema_3 = np.mean(tick_list[-3:])

        gains  = [x for x in diff_list[-3:] if x > 0]
        losses = [-x for x in diff_list[-3:] if x < 0]
        avg_gain = np.mean(gains)  if gains  else 1e-4
        avg_loss = np.mean(losses) if losses else 1e-4
        rs = avg_gain / avg_loss
        rsi_3 = 100 - (100 / (1 + rs))

        max_tick = max(tick_list[-3:])
        min_tick = min(tick_list[-3:])
        percent_b = (tick_list[-1] - min_tick) / (max_tick - min_tick + 1e-4)

        # --- Padrão / momento ----------------------------------------------------
        cum_diff_w8   = sum(diff_list[-8:])
        pct_up_last16 = (sum(1 for x in diff_list[-16:] if x > 0) / 16
                          if len(diff_list) >= 16 else 0.5)

        time_since_flip = self.tick_counter - self.last_flip_index
        flip_density = sum(1 for i in range(1, len(dir_list))
                           if dir_list[i] != dir_list[i - 1])

        std_diff_w16 = np.std(diff_list[-16:]) if len(diff_list) >= 16 else 0.0

        # --- Monta dicionário ----------------------------------------------------
        return {
            "tick_diff": diff_list[-1],
            "tick_direction": dir_list[-1],
            "tick_prev_direction": dir_list[-2] if len(dir_list) >= 2 else 0,
            "ema_1": ema_1,
            "ema_3": ema_3,
            "rsi_3": rsi_3,
            "percent_b": percent_b,
            "dir_run_len": self.current_run_len,
            "dir_run_len_norm": self.current_run_len / self.window,
            "cum_diff_w8": cum_diff_w8,
            "pct_up_last16": pct_up_last16,
            "time_since_flip": time_since_flip,
            "flip_density_w32": flip_density,
            "std_diff_w16": std_diff_w16,
        }
