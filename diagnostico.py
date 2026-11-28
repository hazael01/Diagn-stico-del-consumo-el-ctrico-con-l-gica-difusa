# Diagnóstico completo: pronóstico -> comparación con lo habitual -> prioridad -> acciones de ahorro

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import datos
import difuso
import pronostico
import recomendaciones

RESPUESTAS_SI = {"si", "sí", "s"}
RESPUESTAS_NO = {"no", "n"}
RESPUESTAS_NO_SE = {"no se", "no sé", "ns", ""}


def diagnosticar_valores(cuantiles, referencia, hechos, registro):
    # Núcleo común: con P10/P50/P90 y la referencia calcula la prioridad y evalúa las reglas
    entradas = difuso.entradas(cuantiles["P50"], cuantiles["P90"], cuantiles["P10"], referencia)
    prioridad = difuso.calcular_prioridad(entradas["exceso"], entradas["amplitud"]) if entradas else None
    aplican, confirmar = recomendaciones.evaluar_todas(registro, hechos)
    return {"cuantiles": cuantiles, "referencia": referencia, "entradas": entradas,
            "prioridad": prioridad, "aplican": aplican, "confirmar": confirmar}


def diagnosticar_corte(serie, corte, hechos, registro):
    # Con datos históricos: revisa las 144 lecturas, pronostica y al final revela la lectura real
    corte = pd.Timestamp(corte)
    objetivo = corte + datos.INTERVALO
    lecturas = datos.contexto(serie, corte)
    if lecturas is None:
        return {"corte": corte, "objetivo": objetivo, "error": "Historial insuficiente: no hay 144 lecturas consecutivas hasta el corte."}
    cuantiles = pronostico.pronosticar(lecturas)
    resultado = diagnosticar_valores(cuantiles, datos.consumo_habitual(serie, objetivo), hechos, registro)
    real = serie.get(objetivo)
    ultima = float(lecturas[-1])
    resultado.update({"corte": corte, "objetivo": objetivo, "lecturas": lecturas, "ultima": ultima, "real": real})
    if real is not None:
        resultado["error_chronos"] = abs(cuantiles["P50"] - real)
        resultado["error_ultima"] = abs(ultima - real)
    return resultado


def comparar_con_habitual(p50, referencia):
    diferencia = (p50 - referencia) / referencia * 100
    if abs(diferencia) < 5:
        return "prácticamente igual que lo habitual"
    return f"{abs(diferencia):.0f} % {'arriba' if diferencia > 0 else 'abajo'} de lo habitual"


def mensaje_nivel(nivel):
    return {"baja": "No es urgente revisar; el consumo esperado está dentro de lo normal.",
            "media": "Conviene revisar qué aparatos están encendidos cuando puedas.",
            "alta": "Revisa ahora qué aparatos están encendidos: se espera un consumo bastante mayor al habitual."}[nivel]


def mostrar_diagnostico(resultado, registro):
    if "corte" in resultado:
        print(f"Última lectura: {resultado['corte']:%d/%m/%Y %H:%M}   Intervalo pronosticado: "
              f"{resultado['objetivo']:%d/%m/%Y %H:%M}")
    if "error" in resultado:
        print(f"  {resultado['error']}")
        return
    q = resultado["cuantiles"]
    print(f"Consumo esperado en los siguientes 10 min: {q['P50']:.1f} Wh "
          f"(banda probable de {q['P10']:.1f} a {q['P90']:.1f} Wh)")
    referencia = resultado["referencia"]
    if referencia is None or referencia <= 0:
        print("Consumo habitual: sin dato. Falta la referencia de los 14 días anteriores,")
        print("  así que la prioridad queda sin calcular. El pronóstico de arriba sí es válido.")
    else:
        print(f"Consumo habitual a esa hora (mediana de 14 días): {referencia:.1f} Wh -> el pronóstico está "
              f"{comparar_con_habitual(q['P50'], referencia)}")
        difuso.mostrar_traza(resultado["prioridad"])
        print(f"  {mensaje_nivel(resultado['prioridad']['nivel'])}")
    print()
    recomendaciones.mostrar_recomendaciones(registro, resultado["aplican"], resultado["confirmar"])
    if resultado.get("real") is not None:
        print(f"\nLectura real (revelada al final): {resultado['real']:.0f} Wh")
        print(f"  Error de Chronos |P50 - real| = {resultado['error_chronos']:.1f} Wh;  "
              f"error de la última lectura ({resultado['ultima']:.0f} Wh) = {resultado['error_ultima']:.1f} Wh")


def graficar_corte(resultado, nombre, titulo):
    # Últimas 24 h, la banda P10-P90 del siguiente intervalo, la referencia y la lectura real
    horas = pd.date_range(end=resultado["corte"], periods=datos.LECTURAS_CONTEXTO, freq=datos.INTERVALO)
    q = resultado["cuantiles"]
    figura, eje = plt.subplots(figsize=(10, 3.6))
    eje.plot(horas, resultado["lecturas"], color="#4a6fa5", linewidth=1, label="144 lecturas de contexto")
    eje.errorbar([resultado["objetivo"]], [q["P50"]], yerr=[[q["P50"] - q["P10"]], [q["P90"] - q["P50"]]],
                 fmt="o", color="#e8a33d", capsize=6, label="P50 con banda P10–P90")
    if resultado["referencia"]:
        eje.axhline(resultado["referencia"], color="gray", linestyle="--", linewidth=1, label="consumo habitual")
    if resultado.get("real") is not None:
        eje.plot([resultado["objetivo"]], [resultado["real"]], "x", color="#c0504d", markersize=10, mew=2,
                 label="lectura real")
    eje.set_title(titulo)
    eje.set_ylabel("Wh por 10 min")
    eje.legend(fontsize=8, loc="upper left")
    return datos.guardar(figura, nombre)


def leer_hecho(clave, definicion, texto):
    # Convierte la respuesta del usuario; "no sé" o vacío queda como desconocido
    texto = texto.strip().lower()
    if texto in RESPUESTAS_NO_SE:
        return recomendaciones.DESCONOCIDO
    if definicion["tipo"] == "si_no":
        if texto in RESPUESTAS_SI:
            return True
        if texto in RESPUESTAS_NO:
            return False
        raise ValueError("Responde sí, no o no sé.")
    try:
        valor = float(texto.replace(",", "."))
    except ValueError:
        raise ValueError(f"'{texto}' no es un número.")
    if not definicion["minimo"] <= valor <= definicion["maximo"]:
        raise ValueError(f"Debe estar entre {definicion['minimo']} y {definicion['maximo']}.")
    return valor


def preguntar(mensaje, convertir):
    while True:
        try:
            texto = input(mensaje)
        except EOFError:
            raise SystemExit("\nSin entrada; se cancela.")
        try:
            return convertir(texto)
        except ValueError as error:
            print(f"  Entrada inválida -> {error}  Intenta de nuevo.")


def cuestionario(registro):
    # Los datos de cada aparato se piden por separado; el consumo total no dice qué aparato es
    print("\nDatos de los aparatos (responde sí, no o deja vacío si no sabes):")
    hechos = {}
    for clave, definicion in registro["hechos"].items():
        if clave.startswith("aa_") and clave != "aa_encendido" and hechos.get("aa_encendido") is False:
            continue
        hechos[clave] = preguntar(f"  {definicion['pregunta']} ", lambda t, c=clave, d=definicion: leer_hecho(c, d, t))
    return hechos


def leer_fecha(texto):
    try:
        return pd.Timestamp(pd.to_datetime(texto.strip(), format="%d/%m/%Y %H:%M"))
    except ValueError:
        raise ValueError(f"'{texto}' no tiene el formato DD/MM/AAAA HH:MM.")


def consulta_propia(serie, registro):
    print(f"\nEl histórico va del {serie.index.min():%d/%m/%Y %H:%M} al {serie.index.max():%d/%m/%Y %H:%M}.")
    corte = preguntar("Fecha y hora de la última lectura disponible (DD/MM/AAAA HH:MM): ", leer_fecha)
    hechos = cuestionario(registro)
    print()
    mostrar_diagnostico(diagnosticar_corte(serie, corte, hechos, registro), registro)


def estadisticas_historicas(serie, paso=7):
    # Corre Chronos en muchos cortes para ver cómo se reparten exceso, amplitud y errores
    import torch
    indices = range(datos.LECTURAS_CONTEXTO + 14 * 144, len(serie) - 1, paso)
    valores = serie.to_numpy()
    contextos = [torch.tensor(valores[i - datos.LECTURAS_CONTEXTO + 1:i + 1], dtype=torch.float32) for i in indices]
    cuantiles, _ = pronostico.cargar_modelo().predict_quantiles(inputs=contextos, prediction_length=1,
                                                                quantile_levels=pronostico.CUANTILES)
    cuantiles = cuantiles[:, 0, :].numpy()
    referencias = np.array([datos.consumo_habitual(serie, serie.index[i + 1]) for i in indices])
    reales = valores[np.array(indices) + 1]
    return {"exceso": np.maximum(0, (cuantiles[:, 1] - referencias) / referencias * 100),
            "amplitud": (cuantiles[:, 2] - cuantiles[:, 0]) / referencias * 100,
            "error_chronos": np.abs(cuantiles[:, 1] - reales),
            "error_ultima": np.abs(valores[np.array(indices)] - reales),
            "cobertura": (reales >= cuantiles[:, 0]) & (reales <= cuantiles[:, 2])}


def graficar_estadisticas(est):
    figura, ejes = plt.subplots(1, 2, figsize=(12, 3.6))
    ejes[0].hist(np.clip(est["exceso"], 0, 200), bins=50, color="#4a6fa5")
    for corte in (15, 50, 100):
        ejes[0].axvline(corte, color="#c0504d", linestyle="--", linewidth=0.8)
    ejes[0].set_title("Exceso en el histórico (líneas: cortes de las funciones)")
    ejes[0].set_xlabel("Exceso (%), recortado en 200")
    ejes[1].hist(np.clip(est["amplitud"], 0, 300), bins=50, color="#4a6fa5")
    for corte in (25, 70, 150):
        ejes[1].axvline(corte, color="#c0504d", linestyle="--", linewidth=0.8)
    ejes[1].set_title("Amplitud en el histórico")
    ejes[1].set_xlabel("Amplitud relativa (%), recortada en 300")
    figura.tight_layout()
    return datos.guardar(figura, "grafica3_distribucion_entradas.png")


def mostrar_estadisticas(est):
    n = len(est["exceso"])
    print(f"Chronos en {n:,} cortes del histórico (uno cada 70 min, desde que hay 14 días previos):")
    print(f"  Exceso: {np.mean(est['exceso'] == 0):.1%} de los cortes con 0 %; P75 {np.percentile(est['exceso'], 75):.1f} %, "
          f"P85 {np.percentile(est['exceso'], 85):.1f} %, P90 {np.percentile(est['exceso'], 90):.1f} %")
    print(f"  Amplitud: P25 {np.percentile(est['amplitud'], 25):.1f} %, mediana {np.median(est['amplitud']):.1f} %, "
          f"P75 {np.percentile(est['amplitud'], 75):.1f} %, P90 {np.percentile(est['amplitud'], 90):.1f} %")
    print(f"  Error medio: Chronos {est['error_chronos'].mean():.2f} Wh, última lectura {est['error_ultima'].mean():.2f} Wh")
    print(f"  La lectura real cayó dentro de la banda P10–P90 en el {est['cobertura'].mean():.1%} de los cortes")
