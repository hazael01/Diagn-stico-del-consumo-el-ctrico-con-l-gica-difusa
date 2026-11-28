# Menú del proyecto: diagnóstico del consumo eléctrico con Chronos-Bolt Tiny y lógica difusa

import datos
import diagnostico
import difuso
import pruebas
import recomendaciones

OPCIONES = {
    "1": "Revisar el histórico (partición train)",
    "2": "Sistema difuso: matriz de Sugeno, funciones y ejemplos",
    "3": "Registro de reglas de recomendación de la CFE",
    "4": "Diagnóstico de un corte del histórico (con datos de tus aparatos)",
    "5": "Pruebas de la sección 6 (H1-H3, C1-C5 y traslape)",
    "6": "Chronos en todo el histórico (justificación de los cortes)",
    "0": "Salir",
}


def mostrar_menu():
    print("\n" + "=" * 70)
    print("DIAGNÓSTICO DEL CONSUMO ELÉCTRICO CON LÓGICA DIFUSA")
    print("=" * 70)
    for clave, texto in OPCIONES.items():
        print(f"  {clave}. {texto}")


def pedir_opcion():
    while True:
        try:
            opcion = input("\nElige una opción: ").strip()
        except EOFError:
            return "0"
        if opcion in OPCIONES:
            return opcion
        print(f"  Opción inválida: '{opcion}'. Escribe un número del 0 al {len(OPCIONES) - 1}.")


def main():
    serie = datos.cargar_historico()
    registro = recomendaciones.cargar_reglas()
    while True:
        mostrar_menu()
        opcion = pedir_opcion()
        if opcion == "0":
            print("Hasta luego.")
            break
        if opcion == "1":
            datos.mostrar_resumen(serie)
        elif opcion == "2":
            difuso.main()
        elif opcion == "3":
            recomendaciones.mostrar_registro(registro)
        elif opcion == "4":
            diagnostico.consulta_propia(serie, registro)
        elif opcion == "5":
            pruebas.main()
        elif opcion == "6":
            estadisticas = diagnostico.estadisticas_historicas(serie)
            diagnostico.mostrar_estadisticas(estadisticas)
            print(f"Gráfica: {diagnostico.graficar_estadisticas(estadisticas)}")


if __name__ == "__main__":
    main()
