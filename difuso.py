# Prioridad de verificación con un sistema difuso Sugeno de orden cero (9 reglas)

import numpy as np
import matplotlib.pyplot as plt

from datos import guardar

EXCESO_MAX = 300      # el eje de las gráficas; arriba de esto todo es "alto"
AMPLITUD_MAX = 400

# Trapecios (a, b, c, d); si b == c es triángulo. Los vecinos se cruzan de modo que sus grados sumen 1.
# Cortes según 1,961 cortes del histórico: exceso P75 = 19.5 %, P85 = 45.5 %, P90 = 84 %;
# amplitud P25 = 53 %, mediana = 72 %, P75 = 120 %
EXCESO = {
    "bajo": (0, 0, 15, 50),
    "medio": (15, 50, 50, 100),
    "alto": (50, 100, np.inf, np.inf),
}
AMPLITUD = {
    "estrecha": (0, 0, 25, 70),
    "media": (25, 70, 70, 150),
    "amplia": (70, 150, np.inf, np.inf),
}

# Salida constante de cada regla: el exceso sube 35 puntos por nivel y la banda 10
REGLAS = {
    ("bajo", "estrecha"): 10, ("bajo", "media"): 20, ("bajo", "amplia"): 30,
    ("medio", "estrecha"): 45, ("medio", "media"): 55, ("medio", "amplia"): 65,
    ("alto", "estrecha"): 75, ("alto", "media"): 85, ("alto", "amplia"): 95,
}
CORTES_NIVEL = {"media": 40, "alta": 70}     # baja < 40 <= media < 70 <= alta


def trapecio(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    subida = np.ones_like(x) if a == b else np.clip((x - a) / (b - a), 0, 1)
    bajada = np.ones_like(x) if np.isinf(d) or c == d else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(subida, bajada)


def entradas(p50, p90, p10, referencia):
    # Las dos fórmulas de la sección 3; sin referencia válida no hay entradas
    if referencia is None or referencia <= 0:
        return None
    exceso = max(0.0, (p50 - referencia) / referencia * 100)
    amplitud = (p90 - p10) / referencia * 100
    return {"exceso": exceso, "amplitud": amplitud}


def fuzzificar(exceso, amplitud):
    return {"exceso": {n: float(trapecio(exceso, *p)) for n, p in EXCESO.items()},
            "amplitud": {n: float(trapecio(amplitud, *p)) for n, p in AMPLITUD.items()}}


def nivel(prioridad):
    if prioridad >= CORTES_NIVEL["alta"]:
        return "alta"
    return "media" if prioridad >= CORTES_NIVEL["media"] else "baja"


def calcular_prioridad(exceso, amplitud):
    # Fuerza con mínimo y salida con promedio ponderado de las constantes
    grados = fuzzificar(exceso, amplitud)
    activas = []
    for (termino_exceso, termino_amplitud), constante in REGLAS.items():
        fuerza = min(grados["exceso"][termino_exceso], grados["amplitud"][termino_amplitud])
        if fuerza > 0:
            activas.append({"exceso": termino_exceso, "amplitud": termino_amplitud,
                            "fuerza": fuerza, "constante": constante})
    suma_fuerzas = sum(r["fuerza"] for r in activas)
    prioridad = sum(r["fuerza"] * r["constante"] for r in activas) / suma_fuerzas
    return {"exceso": exceso, "amplitud": amplitud, "grados": grados, "reglas": activas,
            "suma_fuerzas": suma_fuerzas, "prioridad": prioridad, "nivel": nivel(prioridad)}


def mostrar_traza(resultado):
    print(f"Entradas: exceso {resultado['exceso']:.1f} %, amplitud {resultado['amplitud']:.1f} %")
    for variable, grados in resultado["grados"].items():
        print(f"  {variable:<9} -> " + ", ".join(f"{k} {v:.3f}" for k, v in grados.items()))
    print("  Reglas activadas (fuerza = mínimo de los dos grados):")
    for r in resultado["reglas"]:
        print(f"    SI exceso es {r['exceso']} Y banda es {r['amplitud']} ENTONCES prioridad = "
              f"{r['constante']}   (fuerza {r['fuerza']:.3f})")
    numerador = " + ".join(f"{r['fuerza']:.3f}x{r['constante']}" for r in resultado["reglas"])
    print(f"  Promedio ponderado: ({numerador}) / {resultado['suma_fuerzas']:.3f} "
          f"= {resultado['prioridad']:.1f}")
    print(f"  Prioridad de verificación: {resultado['prioridad']:.1f} / 100 -> {resultado['nivel'].upper()}")


def mostrar_matriz():
    terminos_amplitud = list(AMPLITUD)
    print("Matriz de Sugeno (salida constante de cada regla):")
    print(f"  {'exceso \\ banda':<15}" + "".join(f"{t:>10}" for t in terminos_amplitud))
    for termino_exceso in EXCESO:
        print(f"  {termino_exceso:<15}" + "".join(f"{REGLAS[(termino_exceso, t)]:>10}" for t in terminos_amplitud))
    print(f"  Escala: baja < {CORTES_NIVEL['media']} <= media < {CORTES_NIVEL['alta']} <= alta")


def graficar_pertenencia():
    figura, ejes = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.linspace(0, 200, 801)
    for nombre, p in EXCESO.items():
        ejes[0].plot(x, trapecio(x, *p), label=nombre, linewidth=2)
    ejes[0].set_title("Exceso pronosticado (%)")
    x = np.linspace(0, 250, 801)
    for nombre, p in AMPLITUD.items():
        ejes[1].plot(x, trapecio(x, *p), label=nombre, linewidth=2)
    ejes[1].set_title("Amplitud relativa de la banda P10–P90 (%)")
    for eje in ejes:
        eje.set_ylim(-0.05, 1.08)
        eje.set_ylabel("Grado de pertenencia")
        eje.legend()
        eje.grid(alpha=0.3)
    figura.tight_layout()
    return guardar(figura, "grafica1_funciones_pertenencia.png")


def graficar_superficie():
    excesos = np.linspace(0, 150, 151)
    amplitudes = np.linspace(0, 250, 126)
    malla = np.array([[calcular_prioridad(e, a)["prioridad"] for e in excesos] for a in amplitudes])
    figura, eje = plt.subplots(figsize=(7, 4.5))
    imagen = eje.pcolormesh(excesos, amplitudes, malla, cmap="RdYlGn_r", vmin=0, vmax=100, shading="auto")
    contornos = eje.contour(excesos, amplitudes, malla, levels=[40, 70], colors="black", linewidths=1)
    eje.clabel(contornos, fmt="%d")
    eje.set_xlabel("Exceso (%)")
    eje.set_ylabel("Amplitud relativa (%)")
    eje.set_title("Prioridad de verificación (líneas en 40 y 70)")
    figura.colorbar(imagen, label="Prioridad")
    return guardar(figura, "grafica2_superficie_sugeno.png")


def main():
    mostrar_matriz()
    print()
    for exceso, amplitud in ((0, 60), (50, 60), (80, 100)):
        mostrar_traza(calcular_prioridad(exceso, amplitud))
        print()
    print(f"Gráficas: {graficar_pertenencia()} y {graficar_superficie()}")


if __name__ == "__main__":
    main()
