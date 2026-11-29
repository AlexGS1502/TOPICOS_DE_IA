import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyswarms as ps
from scipy.spatial.distance import cdist

np.random.seed(3)

# =============================================================================
# PARÁMETROS GENERALES
# =============================================================================
CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_DATOS = os.path.join(CARPETA, "cultivos_guasave.csv")

N_SENSORES_DEFAULT = 5      # sensores si el usuario solo presiona Enter
N_SENSORES_MAX = 20         # máximo de sensores permitido
N_PARTICULAS = 30           # tamaño del enjambre
ITERACIONES = 200           # criterio de parada
OPCIONES = {"w": 0.7, "c1": 1.5, "c2": 1.5}   # inercia, cognitiva, social

CAPACIDAD_CAMPO = 35.0      # máximo de agua que el suelo retiene; arriba hay exceso
PUNTO_MARCHITEZ = 23.0      # la planta ya no puede tomar agua
# Fracción p del agua disponible que cada cultivo puede usar sin estrés 
FRACCION_P = {"Maíz": 0.55, "Tomate": 0.40, "Chile": 0.30}
# Salinidad máxima tolerada sin pérdida de rendimiento 
SAL_TOLERADA = {"Maíz": 1.7, "Tomate": 2.5, "Chile": 1.5}
# Pesos de cada factor en la importancia
PESOS = {"humedad": 0.4, "salinidad": 0.3, "elevacion": 0.2, "temperatura": 0.1}


# =============================================================================
# 1. LECTURA DE DATOS
# =============================================================================
def cargar_datos():
    df = pd.read_csv(ARCHIVO_DATOS, encoding="utf-8")
    lat0, lon0 = df["latitud"].min(), df["longitud"].min() 
    df["y"] = (df["latitud"] - lat0) * 111320
    df["x"] = (df["longitud"] - lon0) * 111320 * np.cos(np.radians(lat0))
    return df


def metros_a_coordenadas(sensores, df):

    lat0, lon0 = df["latitud"].min(), df["longitud"].min()
    lat = lat0 + sensores[:, 1] / 111320
    lon = lon0 + sensores[:, 0] / (111320 * np.cos(np.radians(lat0)))
    return lat, lon


# =============================================================================
# 2. IMPORTANCIA DE CADA PUNTO
# =============================================================================
def umbral_riego(cultivo):
    return CAPACIDAD_CAMPO - FRACCION_P[cultivo] * (CAPACIDAD_CAMPO - PUNTO_MARCHITEZ)


def normalizar(s):

    return (s - s.min()) / (s.max() - s.min())


def calcular_importancia(df):
    umbral = df["cultivo"].map(umbral_riego)
    tolera = df["cultivo"].map(SAL_TOLERADA)

    falta = (umbral - df["humedad"]).clip(lower=0)
    exceso = (df["humedad"] - CAPACIDAD_CAMPO).clip(lower=0)
    f_humedad = falta + exceso
    f_sal = (df["salinidad"] - tolera).clip(lower=0)
    f_elev = (df["elevacion"] - df["elevacion"].mean()).abs()
    f_temp = df["temperatura"]

    return (PESOS["humedad"] * normalizar(f_humedad)
            + PESOS["salinidad"] * normalizar(f_sal)
            + PESOS["elevacion"] * normalizar(f_elev)
            + PESOS["temperatura"] * normalizar(f_temp)).values


# =============================================================================
# 3. FUNCIÓN OBJETIVO
# =============================================================================
def distancia_ponderada(sensores, puntos, importancia):
    d = cdist(puntos, sensores).min(axis=1)
    return np.sum(importancia * d) / np.sum(importancia)


def crear_fitness(puntos, importancia):
    def fitness(particulas):
        return np.array([distancia_ponderada(p.reshape(-1, 2), puntos, importancia)
                         for p in particulas])
    return fitness


# =============================================================================
# 4. PSO
# =============================================================================
def limites_busqueda(n_sensores, ancho, alto):
    return np.zeros(2 * n_sensores), np.tile([ancho, alto], n_sensores)


def pso_pyswarms(puntos, importancia, n_sensores, ancho, alto):
    optimizador = ps.single.GlobalBestPSO(n_particles=N_PARTICULAS, dimensions=2 * n_sensores,
                                          options=OPCIONES,
                                          bounds=limites_busqueda(n_sensores, ancho, alto))
    costo, pos = optimizador.optimize(crear_fitness(puntos, importancia),
                                      iters=ITERACIONES, verbose=False)
    return costo, pos.reshape(-1, 2), np.array(optimizador.cost_history)


# =============================================================================
# MÉTODOS DE COMPARACIÓN
# =============================================================================
def distancia_azar(puntos, importancia, n, ancho, alto, repeticiones=30):
    rng = np.random.default_rng(0)
    return np.mean([distancia_ponderada(rng.uniform([0, 0], [ancho, alto], (n, 2)),
                                        puntos, importancia)
                    for _ in range(repeticiones)])


def cuadricula(n, ancho, alto):
    cols = int(np.ceil(np.sqrt(n)))
    filas = int(np.ceil(n / cols))
    xs = (np.arange(cols) + 0.5) * ancho / cols
    ys = (np.arange(filas) + 0.5) * alto / filas
    return np.array([[x, y] for y in ys for x in xs])[:n]


# =============================================================================
# 5. CONFIGURACIONES DE TERRENO
# =============================================================================
def crear_escenarios(base, ancho):
    rng = np.random.default_rng(1)

    salino = base.copy()                                  
    zona = (salino.x < 4000) & (salino.y < 4000)
    salino.loc[zona, "salinidad"] += 2.0

    irregular = base.copy()                              
    m = irregular.elevacion.mean()
    irregular["elevacion"] = m + 3 * (irregular.elevacion - m) + rng.normal(0, 5, len(irregular))

    sequia = base.copy()                                   
    sequia.loc[sequia.x > ancho / 2, "humedad"] *= 0.5

    return {
        "B) Zona salina (mal drenaje)": salino,
        "C) Terreno irregular": irregular,
        "D) Sequía en mitad derecha": sequia,
    }


# =============================================================================
# GRÁFICAS
# =============================================================================
COLORES = {"Maíz": "goldenrod", "Tomate": "tomato", "Chile": "seagreen"}


def dibujar_sensores(ax, sensores):
    """Sensores como estrellas."""
    ax.scatter(sensores[:, 0], sensores[:, 1], marker="*", s=380, c="black", label="Sensor", zorder=3)


def grafica_solucion(df, importancia, sensores, historial):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for cult, c in COLORES.items():
        m = (df.cultivo == cult).values
        ax[0].scatter(df.x[m], df.y[m], s=40 + 300 * importancia[m], c=c, alpha=0.7, label=cult)
    dibujar_sensores(ax[0], sensores)
    ax[0].set_title("Ubicación óptima de sensores (tamaño del punto = importancia)")
    ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)"); ax[0].set_aspect("equal")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(historial, color="steelblue")
    ax[1].set_title("Convergencia de PSO")
    ax[1].set_xlabel("Iteración"); ax[1].set_ylabel("Distancia ponderada promedio (m)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "1_solucion_principal.png"), dpi=120, bbox_inches="tight")


def grafica_terrenos(soluciones):
    fig, axs = plt.subplots(2, 2, figsize=(12, 11))
    for ax, (nombre, (d, imp, sens)) in zip(axs.flat, soluciones.items()):
        sc = ax.scatter(d.x, d.y, c=imp, cmap="YlOrRd", s=40 + 250 * imp,
                        edgecolor="gray", vmin=0, vmax=1)
        dibujar_sensores(ax, sens)
        ax.set_title(nombre); ax.set_aspect("equal")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.colorbar(sc, ax=axs, label="Importancia del punto", shrink=0.6)
    fig.savefig(os.path.join(CARPETA, "2_pruebas_terrenos.png"), dpi=110, bbox_inches="tight")


# =============================================================================
# ENTRADA DEL USUARIO
# =============================================================================
def pedir_numero_sensores():
    while True:
        texto = input("¿Cuántos sensores quieres colocar? (1-%d, Enter = %d): "
                      % (N_SENSORES_MAX, N_SENSORES_DEFAULT)).strip()
        if texto == "":
            return N_SENSORES_DEFAULT
        if texto.isdigit() and 1 <= int(texto) <= N_SENSORES_MAX:
            return int(texto)
        print("  Valor no válido. Escribe un número entero entre 1 y %d." % N_SENSORES_MAX)


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================
def main():
    pd.set_option("display.width", 120)

    df = cargar_datos()
    importancia = calcular_importancia(df)
    puntos = df[["x", "y"]].values
    ancho, alto = df.x.max(), df.y.max()
    print("Campo de estudio: %.0f m x %.0f m, %d puntos de muestreo" % (ancho, alto, len(df)))
    print("Rango de humedad sin estrés (FAO-56): "
          + ", ".join("%s %.1f-%.0f %%" % (c, umbral_riego(c), CAPACIDAD_CAMPO) for c in FRACCION_P))
    n_sensores = pedir_numero_sensores()

    top = df[["cultivo", "humedad", "salinidad", "elevacion", "temperatura"]].copy()
    top["importancia"] = importancia
    print("\nPuntos más importantes de vigilar:")
    print(top.sort_values("importancia", ascending=False).head(5).round(2).to_string())

    #Solución principal
    print("\n" + "=" * 70)
    print("SOLUCIÓN PRINCIPAL (%d sensores)" % n_sensores)
    print("=" * 70)
    d_ps, sensores, historial = pso_pyswarms(puntos, importancia, n_sensores, ancho, alto)
    d_cuad = distancia_ponderada(cuadricula(n_sensores, ancho, alto), puntos, importancia)
    d_azar = distancia_azar(puntos, importancia, n_sensores, ancho, alto)

    print("Distancia ponderada promedio - PSO (PySwarms): %.0f m" % d_ps)
    print("Distancia ponderada promedio - Cuadrícula    : %.0f m" % d_cuad)
    print("Distancia ponderada promedio - Al azar       : %.0f m" % d_azar)
    print("\nUbicación de los sensores (PySwarms):")
    print("  Sensor        x (m)      y (m)     Latitud     Longitud")
    lat, lon = metros_a_coordenadas(sensores, df)
    for i, (x, y) in enumerate(sensores):
        print("  %4d     %8.0f   %8.0f   %10.6f   %11.6f" % (i + 1, x, y, lat[i], lon[i]))
    grafica_solucion(df, importancia, sensores, historial)

    #Pruebas: terrenos (el terreno real reutiliza la solución principal)
    print("\n" + "=" * 70)
    print("PRUEBAS: DISTINTAS CONFIGURACIONES DE TERRENO (%d sensores)" % n_sensores)
    print("=" * 70)
    soluciones = {"A) Terreno real": (df, importancia, sensores)}
    filas = [["A) Terreno real", d_azar, d_cuad, d_ps]]
    for nombre, d in crear_escenarios(df, ancho).items():
        imp = calcular_importancia(d)
        dist, sens, _ = pso_pyswarms(puntos, imp, n_sensores, ancho, alto)
        soluciones[nombre] = (d, imp, sens)
        filas.append([nombre, distancia_azar(puntos, imp, n_sensores, ancho, alto),
                      distancia_ponderada(cuadricula(n_sensores, ancho, alto), puntos, imp), dist])
    tabla = pd.DataFrame(filas, columns=["Terreno", "Azar (m)", "Cuadrícula (m)", "PSO (m)"])
    mejor_otro = tabla[["Azar (m)", "Cuadrícula (m)"]].min(axis=1)
    tabla["Reducción PSO (%)"] = 100 * (1 - tabla["PSO (m)"] / mejor_otro)
    metros = ["Azar (m)", "Cuadrícula (m)", "PSO (m)"]
    tabla[metros] = tabla[metros].round().astype(int)
    tabla["Reducción PSO (%)"] = tabla["Reducción PSO (%)"].round(1)
    print(tabla.to_string(index=False))
    grafica_terrenos(soluciones)

    with open(os.path.join(CARPETA, "resultados.txt"), "w", encoding="utf-8") as f:
        f.write("Pruebas en distintas configuraciones de terreno (%d sensores)\n" % n_sensores)
        f.write(tabla.to_string(index=False) + "\n")

    print("\nGráficas guardadas: 1_solucion_principal.png, 2_pruebas_terrenos.png")
    print("Tablas guardadas:   resultados.txt")
    plt.show()


if __name__ == "__main__":
    main()
