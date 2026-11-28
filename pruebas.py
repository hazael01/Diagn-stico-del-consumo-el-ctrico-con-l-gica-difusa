# Pruebas de la sección 6: históricas H1-H3, controladas C1-C5, caso de traslape y revisiones extra

import contextlib
import io
import json
import os

import numpy as np
import pandas as pd

import datos
import difuso
import diagnostico
import recomendaciones

CARPETA_REGISTROS = os.path.join(datos.CARPETA, "registros")

CORTES_HISTORICOS = [("H1", "Mañana", "2016-02-15 06:50"),
                     ("H2", "Mediodía", "2016-03-15 13:50"),
                     ("H3", "Tarde", "2016-04-15 18:40")]

# Hechos del aparato para C2: aire encendido a 25 °C en un cuarto vacío y cerrado
HECHOS_C2 = {"aa_encendido": True, "aa_temperatura": 25, "aa_cuarto_ocupado": False, "aa_cuarto_cerrado": True}
HECHOS_C4 = HECHOS_C2 | {"aa_cuarto_ocupado": None}

CASOS_CONTROLADOS = [
    # id, nombre, P10/P50/P90, referencia, hechos, exceso, amplitud y prioridad esperados (cálculo a mano)
    ("C1", "Consumo habitual", (56, 80, 104), 80, {}, 0, 60, 17.78),
    ("C2", "Exceso", (96, 120, 144), 80, HECHOS_C2, 50, 60, 52.78),
    ("C3", "Exceso y banda amplia", (96, 144, 176), 80, {}, 80, 100, 76.0),
    ("C4", "Dato desconocido", (96, 120, 144), 80, HECHOS_C4, 50, 60, 52.78),
    ("C5", "Sin referencia", (96, 120, 144), None, {}, None, None, None),
    ("C6", "Traslape", (92, 104, 124), 80, {}, 30, 40, 30.0),
]

salida = []


def escribir(texto=""):
    print(texto)
    salida.append(texto)


def capturar(funcion, *argumentos):
    # Guarda lo que imprime una función para que también quede en el registro
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        funcion(*argumentos)
    for linea in buffer.getvalue().rstrip().splitlines():
        escribir(linea)


def correr_historicas(serie, registro):
    escribir("=" * 78)
    escribir("6.1 PRONÓSTICO CON DATOS HISTÓRICOS (partición train)")
    escribir("=" * 78)
    filas = []
    for caso, nombre, texto in CORTES_HISTORICOS:
        pedido = pd.Timestamp(texto)
        corte = datos.siguiente_corte_valido(serie, pedido)
        cambio = "sin cambio" if corte == pedido else f"se usó {corte} porque {pedido} no cumplía"
        escribir(f"\n--- {caso} · {nombre} ---")
        escribir(f"144 lecturas consecutivas y 14 días con la franja objetivo: "
                 f"{'sí' if corte == pedido else 'no'} ({cambio})")
        resultado = diagnostico.diagnosticar_corte(serie, corte, {}, registro)
        capturar(diagnostico.mostrar_diagnostico, resultado, registro)
        diagnostico.graficar_corte(resultado, f"grafica_{caso.lower()}_pronostico.png",
                                   f"{caso} · {nombre}: corte {corte:%d/%m/%Y %H:%M}")
        q, p = resultado["cuantiles"], resultado["prioridad"]
        filas.append({
            "Caso": caso, "Corte": f"{corte:%d/%m/%Y %H:%M}", "Hora objetivo": f"{resultado['objetivo']:%H:%M}",
            "P10": round(q["P10"], 1), "P50": round(q["P50"], 1), "P90": round(q["P90"], 1),
            "Consumo habitual": round(resultado["referencia"], 1), "Lectura real": round(resultado["real"], 1),
            "Exceso (%)": round(p["exceso"], 1), "Amplitud (%)": round(p["amplitud"], 1),
            "Prioridad": round(p["prioridad"], 1), "Nivel": p["nivel"],
            "Reglas activadas": "; ".join(f"{r['exceso']}/{r['amplitud']} ({r['fuerza']:.2f})" for r in p["reglas"]),
            "Error Chronos (Wh)": round(resultado["error_chronos"], 1),
            "Error última lectura (Wh)": round(resultado["error_ultima"], 1),
            "Cambio de corte": cambio,
        })
    escribir("\nResumen de errores absolutos:")
    for f in filas:
        mejor = "Chronos" if f["Error Chronos (Wh)"] < f["Error última lectura (Wh)"] else "última lectura"
        if f["Error Chronos (Wh)"] == f["Error última lectura (Wh)"]:
            mejor = "empate"
        escribir(f"  {f['Caso']}: Chronos {f['Error Chronos (Wh)']} Wh, última lectura "
                 f"{f['Error última lectura (Wh)']} Wh -> mejor: {mejor}")
    return filas


def correr_controladas(registro):
    escribir("\n" + "=" * 78)
    escribir("6.2 PRUEBAS CONTROLADAS DE LAS REGLAS")
    escribir("=" * 78)
    filas = []
    for caso, nombre, (p10, p50, p90), referencia, hechos, exceso_esp, amplitud_esp, prioridad_esp in CASOS_CONTROLADOS:
        escribir(f"\n--- {caso} · {nombre}: P10/P50/P90 = {p10}/{p50}/{p90} Wh, referencia "
                 f"{referencia if referencia is not None else 'sin dato'} ---")
        if hechos:
            escribir("Hechos del aparato: " + ", ".join(f"{k} = {'desconocido' if v is None else v}"
                                                         for k, v in hechos.items()))
        resultado = diagnostico.diagnosticar_valores({"P10": p10, "P50": p50, "P90": p90}, referencia, hechos, registro)
        capturar(diagnostico.mostrar_diagnostico, resultado, registro)
        p = resultado["prioridad"]
        if prioridad_esp is None:
            paso = p is None
            esperado = "Muestra el pronóstico y avisa que falta la referencia; prioridad sin calcular"
            obtenido = "Prioridad sin calcular; se mostró el pronóstico y el aviso" if paso else f"Prioridad {p['prioridad']:.1f}"
        else:
            paso = (abs(p["exceso"] - exceso_esp) < 0.01 and abs(p["amplitud"] - amplitud_esp) < 0.01
                    and abs(p["prioridad"] - prioridad_esp) < 0.01)
            esperado = (f"Exceso {exceso_esp} %, amplitud {amplitud_esp} %, prioridad {prioridad_esp} "
                        f"({difuso.nivel(prioridad_esp)})")
            obtenido = (f"Exceso {p['exceso']:.1f} %, amplitud {p['amplitud']:.1f} %, prioridad "
                        f"{p['prioridad']:.2f} ({p['nivel']})")
        acciones = ", ".join(r["regla"]["id"] for r in resultado["aplican"]) or "ninguna"
        pendientes = ", ".join(r["regla"]["id"] for r in resultado["confirmar"]) or "ninguna"
        escribir(f"RESULTADO {caso}: {'PASÓ' if paso else 'FALLÓ'}")
        filas.append({"Caso": caso, "Nombre": nombre, "Entradas": f"{p10}/{p50}/{p90} Wh; ref. "
                      f"{referencia if referencia is not None else 'sin dato'}",
                      "Resultado esperado": esperado, "Resultado obtenido": obtenido,
                      "Recomendaciones que aplican": acciones, "Por confirmar": pendientes,
                      "¿Pasó?": "Sí" if paso else "No"})
    return filas


def comprobacion_manual():
    # El caso C6 a mano, paso por paso, para compararlo con lo que da el programa
    escribir("\n" + "=" * 78)
    escribir("COMPROBACIÓN MANUAL DEL CASO EN EL TRASLAPE (C6: exceso 30 %, amplitud 40 %)")
    escribir("=" * 78)
    bajo, medio = (50 - 30) / (50 - 15), (30 - 15) / (50 - 15)
    estrecha, media = (70 - 40) / (70 - 25), (40 - 25) / (70 - 25)
    escribir(f"Exceso 30 %:   bajo = (50-30)/(50-15) = {bajo:.4f};   medio = (30-15)/(50-15) = {medio:.4f};   alto = 0")
    escribir(f"Amplitud 40 %: estrecha = (70-40)/(70-25) = {estrecha:.4f};   media = (40-25)/(70-25) = {media:.4f};   amplia = 0")
    reglas = [("bajo", "estrecha", min(bajo, estrecha), 10), ("bajo", "media", min(bajo, media), 20),
              ("medio", "estrecha", min(medio, estrecha), 45), ("medio", "media", min(medio, media), 55)]
    for e, a, w, c in reglas:
        escribir(f"  Regla {e}/{a}: fuerza = mín = {w:.4f}, constante {c}, producto {w * c:.4f}")
    numerador, denominador = sum(w * c for *_, w, c in reglas), sum(w for *_, w, _ in reglas)
    a_mano = numerador / denominador
    programa = difuso.calcular_prioridad(30, 40)["prioridad"]
    escribir(f"Prioridad = {numerador:.4f} / {denominador:.4f} = {a_mano:.4f}  -> {difuso.nivel(a_mano)}")
    escribir(f"Programa: {programa:.4f}   Coinciden: {'sí' if abs(a_mano - programa) < 1e-9 else 'no'}")
    return abs(a_mano - programa) < 1e-9


def revisiones_extra(serie, registro):
    escribir("\n" + "=" * 78)
    escribir("REVISIONES EXTRA")
    escribir("=" * 78)
    resultados = []

    # Toda entrada válida activa al menos una regla, incluidos los extremos
    excesos = np.concatenate([np.linspace(0, 300, 601), [1e4]])
    amplitudes = np.concatenate([np.linspace(0, 400, 401), [1e4]])
    sin_regla = sum(1 for e in excesos for a in amplitudes if not difuso.calcular_prioridad(e, a)["reglas"])
    resultados.append(("Cobertura de las reglas", f"{len(excesos) * len(amplitudes):,} combinaciones de 0 a 300 % y 0 a 400 % más extremos",
                       f"{sin_regla} combinaciones sin regla activa", sin_regla == 0))

    # Al subir el exceso la prioridad nunca debe bajar
    excesos, amplitudes = np.linspace(0, 200, 401), np.linspace(0, 300, 301)
    malla = np.array([[difuso.calcular_prioridad(e, a)["prioridad"] for e in excesos] for a in amplitudes])
    baja_exceso = np.diff(malla, axis=1).min()
    resultados.append(("Prioridad creciente con el exceso", "Malla de exceso 0-200 % y amplitud 0-300 % (120,701 puntos)",
                       f"cambio mínimo al subir el exceso: {baja_exceso:.4f}", baja_exceso >= -1e-9))

    # Con mínimo y promedio ponderado, ensanchar la banda puede bajar el número unas décimas en los traslapes
    cambios = np.diff(malla, axis=0)
    cruces = [(excesos[j], amplitudes[i]) for i, j in zip(*np.where(cambios < -1e-9))
              if any((malla[i, j] >= c) != (malla[i + 1, j] >= c) for c in difuso.CORTES_NIVEL.values())]
    resultados.append(("Efecto de ensanchar la banda (observación)", "La misma malla",
                       f"en general sube; en los traslapes baja como máximo {-cambios.min():.2f} puntos; cambia de nivel en "
                       f"{len(cruces)} puntos: " + ", ".join(f"exceso {e:g} %, amplitud {a:g} %" for e, a in cruces),
                       None))

    # Activación gradual de R1 (temperatura del aire acondicionado)
    regla = next(r for r in registro["reglas"] if r["id"] == "R1")
    grados = {t: recomendaciones.evaluar_regla(regla, {"aa_encendido": True, "aa_temperatura": t})["grado"]
              for t in (26, 24, 23, 22, 21, 20, 18)}
    esperados = {26: 0.0, 24: 0.0, 23: 0.25, 22: 0.5, 21: 0.75, 20: 1.0, 18: 1.0}
    resultados.append(("Activación gradual de R1", "Aire encendido a 26, 24, 23, 22, 21, 20 y 18 °C",
                       ", ".join(f"{t} °C -> {g:.2f}" for t, g in grados.items()),
                       all(abs(grados[t] - esperados[t]) < 1e-9 for t in esperados)))

    # Historial insuficiente y referencia faltante con datos reales
    inicio = serie.index.min() + pd.Timedelta(hours=10)
    sin_historial = diagnostico.diagnosticar_corte(serie, inicio, {}, registro)
    resultados.append(("Historial insuficiente", f"Corte {inicio} (10 h después del inicio)",
                       sin_historial.get("error", "sin error"), "error" in sin_historial))
    sin_referencia = diagnostico.diagnosticar_corte(serie, serie.index.min() + pd.Timedelta(days=5), {}, registro)
    resultados.append(("Referencia faltante con datos reales", "Corte 5 días después del inicio (no hay 14 días previos)",
                       "prioridad sin calcular" if sin_referencia["prioridad"] is None else "se calculó prioridad",
                       sin_referencia["prioridad"] is None and sin_referencia["referencia"] is None))

    # Una regla que apunta a una fuente inexistente se rechaza al cargar
    malo = {"fuentes": {}, "hechos": registro["hechos"], "reglas": [registro["reglas"][0] | {"fuente": "X"}]}
    ruta = os.path.join(CARPETA_REGISTROS, "_regla_mala.json")
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(malo, archivo)
    try:
        recomendaciones.cargar_reglas(ruta)
        rechazo = "se aceptó"
    except ValueError as error:
        rechazo = f"rechazada: {error}"
    finally:
        os.remove(ruta)
    resultados.append(("Regla sin fuente", "Regla R1 con fuente 'X'", rechazo, rechazo.startswith("rechazada")))

    # Respuestas inválidas del cuestionario
    invalidas = []
    for clave, texto in (("aa_encendido", "tal vez"), ("aa_temperatura", "frío"), ("aa_temperatura", "50")):
        try:
            diagnostico.leer_hecho(clave, registro["hechos"][clave], texto)
        except ValueError as error:
            invalidas.append(f"'{texto}': {error}")
    resultados.append(("Respuestas inválidas", "'tal vez', 'frío' y 50 °C", "; ".join(invalidas), len(invalidas) == 3))

    for nombre, entrada, obtenido, paso in resultados:
        etiqueta = "OBSERVACIÓN" if paso is None else ("PASÓ" if paso else "FALLÓ")
        escribir(f"[{etiqueta}] {nombre}")
        escribir(f"     Entrada:  {entrada}")
        escribir(f"     Obtenido: {obtenido}")
    return resultados


def guardar(historicas, controladas, extra):
    os.makedirs(CARPETA_REGISTROS, exist_ok=True)
    with open(os.path.join(CARPETA_REGISTROS, "pruebas.txt"), "w", encoding="utf-8") as archivo:
        archivo.write("\n".join(salida) + "\n")
    pd.DataFrame(historicas).to_csv(os.path.join(CARPETA_REGISTROS, "pruebas_historicas.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(controladas).to_csv(os.path.join(CARPETA_REGISTROS, "pruebas_controladas.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(extra, columns=["Prueba", "Entrada", "Obtenido", "Pasó"]).to_csv(
        os.path.join(CARPETA_REGISTROS, "revisiones_extra.csv"), index=False, encoding="utf-8-sig")


def main():
    escribir(f"PRUEBAS DEL PROYECTO ({pd.Timestamp.now():%Y-%m-%d %H:%M})")
    serie = datos.cargar_historico()
    registro = recomendaciones.cargar_reglas()
    historicas = correr_historicas(serie, registro)
    controladas = correr_controladas(registro)
    manual = comprobacion_manual()
    extra = revisiones_extra(serie, registro)
    verificables = [r for r in extra if r[3] is not None]
    pasaron = sum(f["¿Pasó?"] == "Sí" for f in controladas) + manual + sum(r[3] for r in verificables)
    total = len(controladas) + 1 + len(verificables)
    escribir(f"\nPruebas con resultado esperado: {pasaron} de {total} pasaron. "
             f"Las históricas H1-H3 se registran completas ({len(historicas)} cortes).")
    guardar(historicas, controladas, extra)
    print(f"Registros en {CARPETA_REGISTROS}")


if __name__ == "__main__":
    main()
