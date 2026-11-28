# Lee el histórico (partición train) y calcula el consumo habitual de una franja

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_DATOS = os.path.join(CARPETA, "datos_hf", "train.parquet")
CARPETA_GRAFICAS = os.path.join(CARPETA, "graficas")

INTERVALO = pd.Timedelta(minutes=10)
LECTURAS_CONTEXTO = 144        # 24 horas de lecturas que recibe Chronos
DIAS_REFERENCIA = 14           # días previos para el consumo habitual


def cargar_historico(ruta=RUTA_DATOS):
    # Solo usamos date y Appliances, ordenados por fecha como pide el documento
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontró {ruta}. Pon train.parquet en la carpeta datos_hf/.")
    df = pd.read_parquet(ruta, columns=["date", "Appliances"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    return df.set_index("date")["Appliances"].astype(float)


def revisar_historico(serie):
    saltos = serie.index.to_series().diff().dropna()
    return {"lecturas": len(serie), "inicio": serie.index.min(), "fin": serie.index.max(),
            "huecos": int((saltos != INTERVALO).sum()), "faltantes": int(serie.isna().sum()),
            "mediana": serie.median(), "maximo": serie.max()}


def contexto(serie, corte):
    # Las 144 lecturas hasta el corte; None si falta alguna en la secuencia
    esperadas = pd.date_range(end=corte, periods=LECTURAS_CONTEXTO, freq=INTERVALO)
    if not esperadas.isin(serie.index).all():
        return None
    valores = serie.loc[esperadas]
    return None if valores.isna().any() else valores.to_numpy()


def consumo_habitual(serie, objetivo):
    # Mediana de la misma franja en los 14 días anteriores; None si falta un día
    fechas = [objetivo - pd.Timedelta(days=k) for k in range(1, DIAS_REFERENCIA + 1)]
    if not all(f in serie.index for f in fechas):
        return None
    lecturas = serie.loc[fechas]
    return None if lecturas.isna().any() else float(np.median(lecturas))


def corte_valido(serie, corte):
    objetivo = corte + INTERVALO
    return contexto(serie, corte) is not None and consumo_habitual(serie, objetivo) is not None


def siguiente_corte_valido(serie, corte):
    # Si el corte pedido no cumple, avanza de 10 en 10 minutos hasta encontrar uno que sí
    actual = corte
    while actual + INTERVALO <= serie.index.max():
        if corte_valido(serie, actual):
            return actual
        actual += INTERVALO
    return None


def guardar(figura, nombre):
    os.makedirs(CARPETA_GRAFICAS, exist_ok=True)
    ruta = os.path.join(CARPETA_GRAFICAS, nombre)
    figura.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(figura)
    return ruta


def mostrar_resumen(serie):
    r = revisar_historico(serie)
    print("=" * 70)
    print("HISTÓRICO: Smart Home Appliance Energy Prediction (partición train)")
    print("=" * 70)
    print(f"Lecturas: {r['lecturas']:,}  del {r['inicio']} al {r['fin']}")
    print(f"Huecos en la secuencia de 10 min: {r['huecos']}   Valores faltantes: {r['faltantes']}")
    print(f"Consumo por intervalo: mediana {r['mediana']:.0f} Wh, máximo {r['maximo']:.0f} Wh")


def main():
    serie = cargar_historico()
    mostrar_resumen(serie)


if __name__ == "__main__":
    main()
