# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 17:00:12 2026

Codigo: Analisis fisiologico

En este codigo se podran encontrar distintos graficos fisiologicos
que son de interes para el trabajo.

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

for ruta in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents):
    if (ruta / 'Codigos_generales' / 'parametros.py').is_file():
        sys.path.insert(0, str(ruta))
        break

from Codigos_generales.parametros import parametros, condiciones_iniciales
from Codigos_generales.modelado_no_lineal import (
    modelo, salidas, variables_algebraicas, entrada_constante, admisible,
    calcular_rama, extraer_rama, ESTADOS, SALIDAS, hallar_equilibrio
)

# =====================================
#             Configuración
# =====================================
P_min, P_max, paso = 50., 150.5, 0.5
P_basal = 93.0
Pss = 7.4

p_base = parametros()
p = parametros()
pg = parametros(g=p_base["g"] * 3)

x0 = condiciones_iniciales(p)
u = entrada_constante(P_basal, Pss)
presiones = np.arange(P_min, P_max, paso)

# Configuración del análisis temporal
P_final = 130.0   # mmHg después del escalón de Pao en t = 0
t_final = 1800.   # min
N_MUESTRAS = 900
MAX_STEP = 5.     # min

COMPARAR_GANANCIA_TEMPORAL = True
GRAFICAR_VARIACIONES_TEMPORALES = True


rama_g = calcular_rama(
    pg,
    presiones,
    P_basal,
    Pss,
    condiciones_iniciales(pg)
)

rama = calcular_rama(
    p,
    presiones,
    P_basal,
    Pss,
    x0
)

Pao, X, Y, Z = extraer_rama(rama)
Paog, Xg, Yg, Zg = extraer_rama(rama_g)


# =====================================
#   Flujo sanguineo vs presion arterial
# =====================================
plt.figure()
plt.plot(Pao, Z["CBF"], label="Ganancia original")
plt.plot(Paog, Zg["CBF"], label="Ganancia ×3")
plt.axvline(x=80, color="gray", linestyle="--")
plt.axvline(x=120, color="gray", linestyle="--")
plt.axvspan(80, 120, color="skyblue", alpha=0.2,
            label="Región de análisis autorregulatorio")
plt.xlabel("Presión arterial [mmHg]")
plt.ylabel("CBF [mL/min]")
plt.legend()
plt.grid()
plt.show()


# =====================================
#   Flujo sanguineo vs autorregulacion
# =====================================
factores_g = np.linspace(0, 5, 101)

# Una sola figura para las tres presiones.
plt.figure()

for presion in [70, 93, 130]:

    CBF = []

    for factor in factores_g:

        # No sobrescribir p: es el modelo de referencia.
        p_experimento = parametros(g=p_base["g"] * factor)

        equilibrio = hallar_equilibrio(
            p_experimento,
            presion,
            Pss,
            condiciones_iniciales(p_experimento)
        )

        if equilibrio["admisible"]:
            CBF.append(equilibrio["auxiliares"]["CBF"])
        else:
            CBF.append(np.nan)

    # Una curva por cada presión, dentro del bucle exterior.
    plt.plot(factores_g, CBF,
             label=f"Pao = {presion} mmHg")

plt.axhline(p_base["Qn"], color="gray", linestyle="--",
            label="CBF basal")

plt.xlabel("Ganancia autorregulatoria [g/g₀]")
plt.ylabel("CBF [mL/min]")
plt.legend()
plt.grid()
plt.show()


# =====================================
#    Flujo sanguineo vs Ca
# =====================================
plt.figure()
plt.plot(X[:, 5], Z["CBF"], label="Distensibilidad arterial")

plt.xlabel("Distensibilidad arterial [mL/mmHg]")
plt.ylabel("CBF [mL/min]")
plt.legend()
plt.grid()
plt.show()


# =====================================
#    Variaciones volumetricas juntas
# =====================================

# Identificar el equilibrio basal
i_basal = np.argmin(np.abs(Pao - P_basal))

# Calcular las variaciones volumétricas
delta_Y = Y - Y[i_basal, :]

plt.figure(figsize=(12, 6))

plt.plot(Pao, delta_Y[:, 0], label="ΔCBV")
plt.plot(Pao, delta_Y[:, 1], label="ΔVLCR")
plt.plot(Pao, delta_Y[:, 2], label="ΔVBR")
plt.plot(Pao, delta_Y[:, 3], label="ΔVtot")

plt.axhline(0, color="black", linestyle="--")
plt.axvline(80, color="gray", linestyle="--")
plt.axvline(110, color="gray", linestyle="--")
plt.axvspan(80, 110, color="skyblue", alpha=0.15)

plt.xlabel("Presión arterial [mmHg]")
plt.ylabel("Variación volumétrica [mL]")
plt.title("Redistribución volumétrica intracraneal")
plt.legend()
plt.grid()
plt.show()


# =====================================
#       Curvas presión-volumen
# =====================================

u = entrada_constante(P_basal, Pss)

# Usamos el estado de equilibrio que ya calculamos.
x_basal = X[i_basal, :].copy()
z0 = variables_algebraicas(0, x_basal, p, u)

delta_V = np.linspace(0, 10, 201)

# Índice del estado, presión asociada, etiqueta y color
compartimentos = [
    (0, "Pa", "Arterial", "red"),
    (3, "Pven", "LCR ventricular", "orange"),
    (1, "Pv", "Venosa", "blue"),
    (4, "PIC", "Intracraneal", "black")
]

fig, ax = plt.subplots(1, 2, figsize=(14, 6))

# Perturbación instantánea de cada compartimento;
# los demás estados quedan fijos, no son nuevos equilibrios.
for indice, presion, nombre, color in compartimentos:

    delta_P = []

    for volumen in delta_V:

        x = x_basal.copy()
        x[indice] += volumen

        z = variables_algebraicas(0, x, p, u)

        delta_P.append(z[presion] - z0[presion])

    ax[0].plot(delta_V, delta_P,
               color=color, label=nombre)

ax[0].set_title("Respuesta instantánea por compartimento")
ax[0].set_xlabel("Incremento de volumen [mL]")
ax[0].set_ylabel("Incremento de presión [mmHg]")
ax[0].legend()
ax[0].grid()


# =====================================
#       Curva intracraneal global
# =====================================

delta_Vtot = np.linspace(0, 30, 301)

delta_PIC = z0["PIC"] * np.expm1(p["kE"] * delta_Vtot)

ax[1].plot(delta_Vtot, delta_PIC, color="black",
           label="Presión intracraneal")

# Comparación de dos incrementos de 5 mL
for a, b, color in [(0, 5, "blue"), (20, 25, "red")]:

    Pa = z0["PIC"] * np.expm1(p["kE"] * a)
    Pb = z0["PIC"] * np.expm1(p["kE"] * b)

    ax[1].plot([a, b, b], [Pa, Pa, Pb],
               linestyle="--", color=color)

    ax[1].annotate(f"ΔP = {Pb-Pa:.2f} mmHg",
                   (b, Pb), xytext=(-5, 8),
                   textcoords="offset points",
                   ha="right", color=color)

ax[1].set_title("Relación presión-volumen intracraneal")
ax[1].set_xlabel("Incremento de volumen total [mL]")
ax[1].set_ylabel("Incremento de PIC [mmHg]")
ax[1].legend()
ax[1].grid()

plt.tight_layout()
plt.show()


# =====================================
# Presiones vs presion arterial
# =====================================
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

presiones_aux = [
    ("PPC", "Presión de perfusión cerebral"),
    ("Pc", "Presión capilar"),
    ("pbar", "Presión intersticial media")
]

for i, (variable, titulo) in enumerate(presiones_aux):

    ax[i].plot(Pao, Z[variable], label="Ganancia original")
    ax[i].plot(Paog, Zg[variable], label="Ganancia ×3")

    ax[i].axvline(80, color="gray", linestyle="--")
    ax[i].axvline(110, color="gray", linestyle="--")

    ax[i].set_title(titulo)
    ax[i].set_xlabel("Presión arterial [mmHg]")
    ax[i].set_ylabel("Presión [mmHg]")
    ax[i].legend()
    ax[i].grid()

plt.tight_layout()
plt.show()


# =====================================
# Volúmenes líquidos vs presion arterial
# =====================================
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

compartimentos = [
    (2, "Volumen intersticial (W)"),
    (3, "Volumen ventricular (Vven)"),
    (4, "Volumen subaracnoideo (Vsas)")
]

for i, (indice, titulo) in enumerate(compartimentos):

    ax[i].plot(Pao, X[:, indice], label="Ganancia original")
    ax[i].plot(Paog, Xg[:, indice], label="Ganancia ×3")

    ax[i].axvline(80, color="gray", linestyle="--")
    ax[i].axvline(110, color="gray", linestyle="--")

    ax[i].set_title(titulo)
    ax[i].set_xlabel("Presión arterial [mmHg]")
    ax[i].set_ylabel("Volumen [mL]")
    ax[i].legend()
    ax[i].grid()

plt.tight_layout()
plt.show()


# =====================================
#     Evolución volumétrica temporal
# =====================================
# Partimos del equilibrio a P_basal y aplicamos, en t=0, un
# escalón de Pao hasta P_final. Pss permanece constante.
# Integramos los seis estados, luego calculamos las cuatro salidas.
# No integramos las salidas como estados independientes.

def evolucion_temporal(parametros_exp, nombre):

    equilibrio_inicial = hallar_equilibrio(
        parametros_exp,
        P_basal,
        Pss,
        condiciones_iniciales(parametros_exp)
    )

    if not equilibrio_inicial["admisible"]:
        raise RuntimeError(f"{nombre}: equilibrio inicial no admisible.")

    xe = equilibrio_inicial["Xe"]

    # La presión final se mantiene fija desde t=0.
    u_final = entrada_constante(P_final, Pss)

    # Muestreo más denso en tiempos cortos.
    if t_final <= 0 or N_MUESTRAS < 2 or MAX_STEP <= 0:
        raise ValueError("Revisar la configuración temporal.")

    tiempo = np.r_[0., np.geomspace(min(1e-4, t_final/100),
                                    t_final, N_MUESTRAS)]

    sol = solve_ivp(
        lambda t, x: modelo(t, x, parametros_exp, u_final),
        (0, t_final),
        xe,
        t_eval=tiempo,
        method="Radau",
        rtol=1e-7,
        atol=1e-9,
        max_step=MAX_STEP
    )

    if not sol.success or not np.isclose(sol.t[-1], t_final):
        raise RuntimeError(f"{nombre}: integración incompleta: {sol.message}")

    # Verificar que las muestras se mantienen dentro del dominio del modelo.
    for t, x in zip(sol.t, sol.y.T):
        if np.any(x <= 0) or not np.all(np.isfinite(x)):
            raise RuntimeError(f"{nombre}: estado no admisible en t={t:g} min.")
        z = variables_algebraicas(t, x, parametros_exp, u_final)
        if not admisible(x, z):
            raise RuntimeError(f"{nombre}: estado no admisible en t={t:g} min.")

    Xt = sol.y
    Yt = salidas(sol.t, Xt, parametros_exp, u_final)

    # Primeras cinco filas: estados volumétricos (excluimos Ca).
    # Cuatro filas restantes: salidas oficiales del modelo.
    volumenes = np.vstack((Xt[:5, :], Yt))
    delta_volumenes = volumenes - volumenes[:, [0]]

    # Medir la distancia al equilibrio que corresponde a la nueva presión.
    equilibrio_final = hallar_equilibrio(
        parametros_exp, P_final, Pss, Xt[:, -1]
    )

    if equilibrio_final["admisible"]:
        xe_final = equilibrio_final["Xe"]
        error = np.max(np.abs((Xt[:, -1] - xe_final) / xe_final))
        print(f"{nombre}: trayectoria completa; desviación relativa final "
              f"respecto del equilibrio encontrado = {error*100:.5g} %")
    else:
        print(f"{nombre}: trayectoria completa; no se pudo verificar el equilibrio final.")

    return sol.t, volumenes, delta_volumenes


configuraciones_temporales = [("Ganancia original", p)]

if COMPARAR_GANANCIA_TEMPORAL:
    configuraciones_temporales.append(("Ganancia ×3", pg))

resultados_temporales = {}

for nombre, parametros_exp in configuraciones_temporales:
    resultados_temporales[nombre] = evolucion_temporal(parametros_exp, nombre)


# =====================================
# Gráfico temporal de todos los volúmenes
# =====================================
nombres = list(ESTADOS[:5]) + list(SALIDAS)
colores = plt.get_cmap("tab10").colors[:len(nombres)]

if GRAFICAR_VARIACIONES_TEMPORALES:
    indice_datos = 2  # delta_volumenes
    etiqueta_y = "Variación volumétrica [mL]"
    prefijo = "Δ"
else:
    indice_datos = 1  # volumenes absolutos
    etiqueta_y = "Volumen [mL]"
    prefijo = ""

# Un panel por configuración, con todos los volúmenes superpuestos.
# Usar las mismas escalas facilita la comparación entre ganancias.
n_config = len(resultados_temporales)
fig, ejes = plt.subplots(1, n_config, figsize=(7*n_config, 6),
                         sharex=True, sharey=True, squeeze=False)

for ax, (nombre, resultado) in zip(ejes.flat, resultados_temporales.items()):

    tiempo = resultado[0]
    datos = resultado[indice_datos]

    for i, volumen in enumerate(nombres):

        ax.plot(tiempo, datos[i, :], color=colores[i],
                label=prefijo + volumen)

    if GRAFICAR_VARIACIONES_TEMPORALES:
        ax.axhline(0, color="gray", linestyle="--")

    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("Tiempo [min]")
    ax.set_ylabel(etiqueta_y)
    ax.set_title(nombre)
    ax.grid()
    ax.legend(ncol=2, fontsize=9)

fig.suptitle(
    f"Evolución de todos los volúmenes | Pao: {P_basal:g} → {P_final:g} mmHg"
)

plt.tight_layout(rect=(0, 0, 1, 0.94))
plt.show()


# =====================================
# Gráfico temporal individual (3 × 3)
# =====================================
fig, ax = plt.subplots(3, 3, figsize=(15, 10), sharex=True)

for i, volumen in enumerate(nombres):

    grafico = ax.flat[i]

    # En cada subplot comparamos el mismo volumen
    # para ambas configuraciones de ganancia.
    for j, (nombre, resultado) in enumerate(resultados_temporales.items()):

        tiempo = resultado[0]
        datos = resultado[indice_datos]

        grafico.plot(tiempo, datos[i, :], label=nombre,
                     linestyle=("-" if j == 0 else "--"))

    if GRAFICAR_VARIACIONES_TEMPORALES:
        grafico.axhline(0, color="gray", linestyle=":")

    grafico.set_xscale("symlog", linthresh=0.01)
    grafico.set_title(volumen)
    grafico.set_xlabel("Tiempo [min]")
    grafico.set_ylabel(f"{prefijo}{volumen} [mL]")
    grafico.grid()
    grafico.legend(fontsize=8)

fig.suptitle(
    f"Respuesta temporal por variable | Pao: {P_basal:g} → {P_final:g} mmHg",
    fontsize=14
)

plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.show()
