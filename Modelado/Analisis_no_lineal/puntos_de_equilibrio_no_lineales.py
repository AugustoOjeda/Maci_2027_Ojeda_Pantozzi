# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:25:52 2026

Codigo: Modelo dinámico y análisis de estabilidad de la distribución 
volumétrica intracraneal y su interacción con la hemodinámica cerebral

En este codigo se analizara bajo que condiciones se puede producir un cambio en el punto de equilibrio

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

# =====================================
#   Librerias y funciones utilizadas
# =====================================

import numpy as np
from scipy.optimize import root

from Codigos_generales.parametros import (
    parametros,
    condiciones_iniciales
)

from Codigos_generales.modelado_no_lineal import (
    modelo,
    crear_entrada,
    ESTADOS
)

import matplotlib.pyplot as plt

from Codigos_generales.modelado_no_lineal import (
    variables_algebraicas
)



# =====================================
#      Definicion de parametros 
# =====================================

p_iniciales= parametros()

p0 = parametros()

# =====================================
#  Analizo si falta algun parametro 
# =====================================

PARAMETROS_REQUERIDOS = [
    "Va0", "Vv0", "Vc0", "W0",
    "Vven0", "Vsas0", "Vcel", "VBR0",
    "Psas0", "kE",
    "a", "b", "G", "M", "alpha", "pbar0",
    "Pv0", "Cv",
    "Gamma", "kstretch", "Ae",
    "k0", "Gep0", "Gpi0",
    "Ra", "Rpre0", "Rpost", "Rb", "Rout",
    "Kf", "Omega", "If",
    "Qn", "Can", "Ad", "Ac", "g", "tau"
]

faltantes = [
    nombre for nombre in PARAMETROS_REQUERIDOS
    if nombre not in p_iniciales
]

if faltantes:
    raise ValueError(
        "Faltan parametros de la v0.4: "
        + ", ".join(faltantes)
    )

p1 = parametros(
    Kf=p0["Kf"] * 0.75
)

p2 = parametros(
    Kf=p0["Kf"] * 0.50
)

p3 = parametros(
    Kf=p0["Kf"] * 0.25
)

for i, p in enumerate([p0, p1, p2, p3]):

    print(f"\nConfiguracion {i}")
    print("Kf:", p["Kf"])
    print("Omega:", p["Omega"])
    print("g:", p["g"])

# =====================================
#   Defino otros puntos para analizar 
# =====================================

p0 = p_iniciales

p1 = parametros(Kf=p0["Kf"] * 0.75)

p2 = parametros(Kf=p0["Kf"] * 0.50)

p3 = parametros(Kf=p0["Kf"] * 0.25)

configuraciones = [p0, p1, p2, p3]

presiones = [93, 70, 130]

x0 = condiciones_iniciales(p_iniciales)

# =====================================
#   Busqueda de puntos de equilibrio
# =====================================

soluciones = []

for presion in presiones:

    entrada = crear_entrada(
        presion, presion, 10
    )

    for i, p in enumerate(configuraciones):

        x_estimado = condiciones_iniciales(p)

        sol = root(
            lambda x: modelo(0, x, p, entrada),
            x_estimado,
            tol=1e-11
        )

        soluciones.append(sol)

        residuo = np.max(np.abs(sol.fun))

        print("\n" + "=" * 50)
        print(f"Presion arterial: {presion} mmHg")
        print(f"Configuracion: {i}")
        print(f"Kf: {p['Kf']:.8f}")
        print(f"Convergencia: {sol.success}")
        print(f"Residuo maximo: {residuo:.4e}")

        for nombre, valor in zip(ESTADOS, sol.x):

            print(f"{nombre:6s} = {valor:.6f}")

        if not sol.success:
            print("ERROR: No convergio")

        elif not np.all(np.isfinite(sol.x)):
            print("ERROR: Estados no finitos")

        elif not np.isfinite(residuo) or residuo > 1e-8:
            print("ERROR: Residuo elevado")

        elif np.any(sol.x <= 0):
            print("ERROR: Equilibrio no admisible")

        else:
            print("Equilibrio con estados positivos")
        
# =====================================
#      Configuracion del barrido
# =====================================

P_min = 50
P_max = 150
P_basal = 93

paso = 0.5

tolerancia = 1e-8

presiones_desc = np.linspace(
    P_basal,
    P_min,
    int(round((P_basal - P_min) / paso)) + 1
)

presiones_asc = np.linspace(
    P_basal,
    P_max,
    int(round((P_max - P_basal) / paso)) + 1
)[1:]

# =====================================
#     Normalizacion de los residuos
# =====================================

escalas = np.array([
    p_iniciales["Qn"],
    p_iniciales["Qn"],
    p_iniciales["If"],
    p_iniciales["If"],
    p_iniciales["If"],
    p_iniciales["Can"] / p_iniciales["tau"]
])

# =====================================
#      Busqueda de equilibrios
# =====================================

resultados = []

xe_basal = x0.copy()

for barrido in [presiones_desc, presiones_asc]:

    x_estimado = xe_basal.copy()

    for presion in barrido:

        entrada = crear_entrada(
            presion, presion, 10
        )

        sol = root(
            lambda x: modelo(
                0, x, p_iniciales, entrada
            ),
            x_estimado,
            tol=1e-11
        )

        Xe = sol.x

        # Residuo normalizado

        residuo = np.max(
            np.abs(sol.fun / escalas)
        )

        # Verificacion numerica

        raiz_valida = (
            sol.success
            and np.all(np.isfinite(Xe))
            and np.isfinite(residuo)
            and residuo <= tolerancia
        )

        # Restricciones fisicas basicas

        fisicamente_posible = (
            np.all(np.isfinite(Xe))
            and np.all(Xe > 0)
        )

        # Restricciones poromecanicas

        if raiz_valida and fisicamente_posible:

            z = variables_algebraicas(
                0, Xe, p_iniciales, entrada
            )

            fisicamente_posible = (
                z["T"] > 0
                and z["kh"] > 0
                and z["Gep"] > 0
                and z["Gpi"] > 0
                and 0 < z["phi"] < 1
                and 0 < z["Ri"] < z["Re"]
            )

        # Clasificacion

        if not raiz_valida:

            estado = "FALLO NUMERICO"

        elif not fisicamente_posible:

            estado = "NO ADMISIBLE"

        else:

            estado = "ADMISIBLE"

        # Almacenamiento de resultados

        resultados.append({
            "Pao": presion,
            "Xe": Xe.copy(),
            "residuo": residuo,
            "convergencia": sol.success,
            "raiz_valida": raiz_valida,
            "admisible": (
                raiz_valida and fisicamente_posible
            ),
            "estado": estado
        })

        # Actualizacion de la estimacion inicial

        if raiz_valida and fisicamente_posible:

            x_estimado = Xe.copy()

            if np.isclose(presion, P_basal):

                xe_basal = Xe.copy()
                
                
# =====================================
#       Analisis de resultados
# =====================================

admisibles = [
    r for r in resultados
    if r["admisible"]
]

no_admisibles = [
    r for r in resultados
    if r["raiz_valida"] and not r["admisible"]
]

fallidos = [
    r for r in resultados
    if not r["raiz_valida"]
]

print("\n" + "=" * 50)
print("RESUMEN DEL BARRIDO")
print("=" * 50)

print("Experimentos:", len(resultados))

print("Equilibrios admisibles:",
      len(admisibles))

print("Equilibrios no admisibles:",
      len(no_admisibles))

print("Busquedas fallidas:",
      len(fallidos))

if admisibles:

    presiones_validas = [
        r["Pao"] for r in admisibles
    ]

    print("Presion minima admisible:",
          min(presiones_validas), "mmHg")

    print("Presion maxima admisible:",
          max(presiones_validas), "mmHg")

if no_admisibles:

    print("\nEQUILIBRIOS NO ADMISIBLES")

    for r in no_admisibles:

        print(f"Pao = {r['Pao']:.2f} mmHg")
        print(r["Xe"])

# =====================================
#       Extraccion de resultados
# =====================================

datos = sorted(
    resultados,
    key=lambda r: r["Pao"]
)

Pao = np.array([
    r["Pao"] for r in datos
])

X = np.full((len(datos), 6), np.nan)

nombres = [
    "Pa", "Pc", "Pv",
    "pbar", "Sbar", "Si",
    "Psas", "Pven",
    "pint", "pext",
    "Q2", "Qep", "Qbf",
    "Qven", "Jf", "Qout",
    "Rven", "T", "phi",
    "delta_Vtot"
]

Z = {
    nombre: np.full(len(datos), np.nan)
    for nombre in nombres
}

for i, r in enumerate(datos):

    if not r["admisible"]:
        continue

    X[i, :] = r["Xe"]

    entrada = crear_entrada(
        r["Pao"], r["Pao"], 10
    )

    z = variables_algebraicas(
        0, r["Xe"], p_iniciales, entrada
    )

    for nombre in nombres:

        Z[nombre][i] = z[nombre]

# Estados del sistema

Va = X[:, 0]
Vv = X[:, 1]
W = X[:, 2]
Vven = X[:, 3]
Vsas = X[:, 4]
Ca = X[:, 5]

# =====================================
#              Graficos
# =====================================

fig, ax = plt.subplots(
    3, 3, figsize=(17, 12)
)

# 1. Volumen ventricular

ax[0, 0].plot(Pao, Vven)
ax[0, 0].set_title("Volumen ventricular")
ax[0, 0].set_ylabel("Volumen [mL]")

# 2. Volumen subaracnoideo

ax[0, 1].plot(Pao, Vsas)
ax[0, 1].set_title("Volumen subaracnoideo")
ax[0, 1].set_ylabel("Volumen [mL]")

# 3. Volumen intersticial

ax[0, 2].plot(Pao, W)
ax[0, 2].set_title("Volumen intersticial")
ax[0, 2].set_ylabel("Volumen [mL]")

# 4. Presiones intracraneales

ax[1, 0].plot(Pao, Z["pbar"], label="ISF")
ax[1, 0].plot(Pao, Z["Psas"], label="SAS")
ax[1, 0].plot(Pao, Z["Pven"], label="Ventricular")

ax[1, 0].set_title("Presiones intracraneales")
ax[1, 0].set_ylabel("Presion [mmHg]")
ax[1, 0].legend()

# 5. Tensiones mecanicas

ax[1, 1].plot(Pao, Z["Sbar"], label="Media")
ax[1, 1].plot(Pao, Z["Si"], label="Periventricular")

ax[1, 1].set_title("Tensiones mecanicas")
ax[1, 1].set_ylabel("Tension [mmHg]")
ax[1, 1].legend()

# 6. Tension ependimaria

ax[1, 2].plot(Pao, Z["T"])
ax[1, 2].axhline(0, color="black")

ax[1, 2].set_title("Tension ependimaria")
ax[1, 2].set_ylabel("Tension [N/m]")

# 7. Flujo sanguineo cerebral

ax[2, 0].plot(Pao, Z["Q2"])

ax[2, 0].axhline(
    p_iniciales["Qn"],
    linestyle="--",
    label="Flujo basal"
)

ax[2, 0].set_title("Flujo sanguineo cerebral")
ax[2, 0].set_ylabel("Caudal [mL/min]")
ax[2, 0].legend()

# 8. Circulacion intersticial

ax[2, 1].plot(Pao, Z["Jf"], label="Jf")
ax[2, 1].plot(Pao, Z["Qep"], label="Qep")
ax[2, 1].plot(Pao, Z["Qbf"], label="Qbf")

ax[2, 1].set_title("Circulacion intersticial")
ax[2, 1].set_ylabel("Caudal [mL/min]")
ax[2, 1].legend()

# 9. Variacion volumetrica total

ax[2, 2].plot(Pao, Z["delta_Vtot"])

ax[2, 2].set_title("Variacion volumetrica total")
ax[2, 2].set_ylabel("Volumen [mL]")

# Configuracion general

for grafico in ax.flat:

    grafico.axvline(
        P_basal,
        color="gray",
        linestyle="--",
        alpha=0.7
    )

    grafico.set_xlabel("Pao [mmHg]")
    grafico.grid(alpha=0.3)

fig.suptitle(
    "Analisis de variables vs presion del sistema",
    fontsize=16
)

plt.tight_layout()
plt.show()