# Pronóstico del siguiente intervalo de 10 min con Chronos-Bolt Tiny (P10, P50 y P90)

import os
import warnings

import torch

from datos import CARPETA

warnings.filterwarnings("ignore")

MODELO_HF = "amazon/chronos-bolt-tiny"
MODELO_LOCAL = os.path.join(CARPETA, "modelo", "chronos-bolt-tiny")
CUANTILES = [0.1, 0.5, 0.9]

_modelo = None


def cargar_modelo():
    # Se carga una sola vez; primero busca la copia local y si no está la baja de Hugging Face
    global _modelo
    if _modelo is None:
        from chronos import BaseChronosPipeline
        origen = MODELO_LOCAL if os.path.exists(os.path.join(MODELO_LOCAL, "model.safetensors")) else MODELO_HF
        _modelo = BaseChronosPipeline.from_pretrained(origen, device_map="cpu", torch_dtype=torch.float32)
    return _modelo


def pronosticar(lecturas):
    # Devuelve P10, P50 y P90 del siguiente intervalo a partir de las 144 lecturas
    contexto = torch.tensor(lecturas, dtype=torch.float32)
    cuantiles, _ = cargar_modelo().predict_quantiles(inputs=contexto, prediction_length=1,
                                                     quantile_levels=CUANTILES)
    p10, p50, p90 = (float(v) for v in cuantiles[0, 0])
    return {"P10": p10, "P50": p50, "P90": p90}
