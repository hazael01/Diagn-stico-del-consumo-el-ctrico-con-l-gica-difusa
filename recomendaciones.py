# Evalúa las reglas de recomendación de la CFE con los hechos que reporta el usuario

import json
import os

from datos import CARPETA

RUTA_REGLAS = os.path.join(CARPETA, "reglas_cfe.json")
DESCONOCIDO = None
GRADO_MINIMO = 0.01      # abajo de esto una regla gradual se considera apagada


def cargar_reglas(ruta=RUTA_REGLAS):
    with open(ruta, encoding="utf-8") as archivo:
        registro = json.load(archivo)
    # Cada regla debe apuntar a una fuente y a hechos que existan, si no, mejor fallar al cargar
    for regla in registro["reglas"]:
        if regla["fuente"] not in registro["fuentes"]:
            raise ValueError(f"La regla {regla['id']} no tiene una fuente válida: {regla['fuente']}")
        for condicion in regla["condiciones"]:
            if condicion["hecho"] not in registro["hechos"]:
                raise ValueError(f"La regla {regla['id']} usa un hecho que no existe: {condicion['hecho']}")
    return registro


def grado_condicion(condicion, valor):
    # Sí/no da 0 o 1; la condición gradual baja en línea recta entre sus dos umbrales
    if "gradual" in condicion:
        uno, cero = condicion["uno_en"], condicion["cero_en"]
        return min(1.0, max(0.0, (cero - valor) / (cero - uno)))
    return 1.0 if valor == condicion["valor"] else 0.0


def evaluar_regla(regla, hechos):
    # Aplica, no aplica o falta confirmar algún dato
    grados, faltan = [], []
    for condicion in regla["condiciones"]:
        valor = hechos.get(condicion["hecho"], DESCONOCIDO)
        if valor is DESCONOCIDO:
            faltan.append(condicion["hecho"])
        else:
            grados.append(grado_condicion(condicion, valor))
    if grados and min(grados) < GRADO_MINIMO:
        return {"estado": "no aplica", "grado": 0.0, "faltan": []}
    if faltan:
        return {"estado": "por confirmar", "grado": min(grados) if grados else None, "faltan": faltan}
    return {"estado": "aplica", "grado": min(grados), "faltan": []}


def evaluar_todas(registro, hechos):
    # Orden: primero las que aplican (mayor grado primero), luego las de confirmar; empate por id
    aplican, confirmar = [], []
    for regla in registro["reglas"]:
        if not any(c["hecho"] in hechos for c in regla["condiciones"]):
            continue
        resultado = evaluar_regla(regla, hechos) | {"regla": regla}
        if resultado["estado"] == "aplica":
            aplican.append(resultado)
        elif resultado["estado"] == "por confirmar":
            confirmar.append(resultado)
    aplican.sort(key=lambda r: (-r["grado"], int(r["regla"]["id"][1:])))
    confirmar.sort(key=lambda r: int(r["regla"]["id"][1:]))
    return aplican, confirmar


def texto_fuente(registro, regla):
    fuente = registro["fuentes"][regla["fuente"]]
    return f"CFE, {fuente['titulo']} ({fuente['anio']}), {regla['ubicacion']}. {fuente['url']}"


def mostrar_recomendaciones(registro, aplican, confirmar):
    if not aplican and not confirmar:
        print("Acciones de ahorro: no hay datos de los aparatos para evaluar las reglas de la CFE.")
        print("  El consumo es el total de la casa; para saber qué aparato revisar hay que responder sus preguntas.")
        return
    if aplican:
        print("Acciones de ahorro sugeridas:")
    for r in aplican:
        regla = r["regla"]
        print(f"  [{regla['id']}] {regla['accion']}  (grado de activación {r['grado']:.2f})")
        print(f"       Regla: {regla['antecedente']}")
        print(f"       Fuente: {texto_fuente(registro, regla)}")
    if confirmar:
        print("Falta confirmar para poder aplicar:")
    for r in confirmar:
        regla = r["regla"]
        preguntas = "; ".join(registro["hechos"][h]["pregunta"] for h in r["faltan"])
        print(f"  [{regla['id']}] {regla['equipo']}: {preguntas}")
        print(f"       Si se confirma, la acción sería: {regla['accion']}")


def mostrar_registro(registro):
    print("=" * 70)
    print(f"REGISTRO DE REGLAS DE RECOMENDACIÓN ({len(registro['reglas'])} reglas)")
    print("=" * 70)
    for regla in registro["reglas"]:
        print(f"[{regla['id']}] {regla['equipo']}")
        print(f"  Entradas: {', '.join(regla['entradas'])}")
        print(f"  Antecedente: {regla['antecedente']}")
        print(f"  Acción: {regla['accion']}")
        print(f"  Fuente: {texto_fuente(registro, regla)}")
        print(f"  Umbrales del documento: {regla['umbrales_documento']}")
        print(f"  Umbrales del equipo: {regla['umbrales_equipo']}")


def main():
    mostrar_registro(cargar_reglas())


if __name__ == "__main__":
    main()
