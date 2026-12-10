# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 11:27:43 2026

Codigo: Modelo dinamico y analisis de estabilidad de la distribucion
volumetrica intracraneal y su interaccion con la hemodinamica cerebral.

Analisis grafico 3D de ramas de equilibrio y trayectorias.

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

# ========================================
#          Librerias utilizadas
# ========================================

import sys
from pathlib import Path

# Directorio raiz del proyecto: Modelado

RUTA_MODELO = Path(__file__).resolve().parent.parent

if str(RUTA_MODELO) not in sys.path:
    sys.path.insert(0, str(RUTA_MODELO))

# Librerias externas

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import root
from scipy.integrate import solve_ivp
from matplotlib.lines import Line2D

# Modulos propios del proyecto

from Codigos_generales.parametros import (
    parametros,
    condiciones_iniciales
)

from Codigos_generales.modelado_no_lineal import (
    modelo,
    crear_entrada,
    variables_algebraicas
)
# =====================================
#       Configuracion general
# =====================================

P_min = 50
P_max = 150
P_basal = 93
paso = 0.5

presiones = np.arange(
    P_min,
    P_max + paso / 2,
    paso
)

P_seleccionadas = [70, 93, 130]

COLORES = {
    70: "tab:blue",
    93: "tab:green",
    130: "tab:purple"
}

t_final = 1800

t_eval = np.concatenate((
    [0.0],
    np.geomspace(1e-4, t_final, 900)
))

CARPETA_IMAGENES = Path("Imagenes_3D")
CARPETA_IMAGENES.mkdir(exist_ok=True)

# =====================================
#     Configuraciones del modelo
# =====================================

p_base = parametros()

configuraciones = [

    (
        "Sano",
        parametros()
    ),

    (
        "Autoreg. deteriorada",
        parametros(g=p_base["g"] * 0.5)
    ),

    (
        "Permeabilidad aumentada",
        parametros(Kf=p_base["Kf"] * 1.5)
    )
]

# =====================================
#      Admisibilidad del modelo
# =====================================

def admisible(x, p, entrada):

    if (
        not np.all(np.isfinite(x))
        or np.any(x <= 0)
    ):
        return False

    try:
        z = variables_algebraicas(
            0, x, p, entrada
        )
    except Exception:
        return False

    condiciones = [
        np.isfinite(z["T"]),
        np.isfinite(z["kh"]),
        np.isfinite(z["Gep"]),
        np.isfinite(z["Gpi"]),
        np.isfinite(z["phi"]),
        np.isfinite(z["Ri"]),
        np.isfinite(z["Re"]),
        z["T"] > 0,
        z["kh"] > 0,
        z["Gep"] > 0,
        z["Gpi"] > 0,
        0 < z["phi"] < 1,
        0 < z["Ri"] < z["Re"]
    ]

    return all(condiciones)

# =====================================
#      Busqueda de equilibrio
# =====================================

def hallar_equilibrio(p, presion, x_estimado):

    entrada = crear_entrada(
        presion, presion, 10
    )

    escalas = np.array([
        p["Qn"],
        p["Qn"],
        p["If"],
        p["If"],
        p["If"],
        p["Can"] / p["tau"]
    ])

    x_ref = condiciones_iniciales(p)

    try:

        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise"
        ):

            sol = root(
                lambda y: modelo(
                    0, y * x_ref, p, entrada
                ) / escalas,
                x_estimado / x_ref,
                tol=1e-10
            )

            xe = sol.x * x_ref

            residuo = np.max(np.abs(sol.fun))

            if (
                sol.success
                and np.isfinite(residuo)
                and residuo <= 1e-8
                and admisible(xe, p, entrada)
            ):
                return xe

    except (
        FloatingPointError,
        np.linalg.LinAlgError
    ):
        pass

    return None

# =====================================
#    Construccion de la rama completa
# =====================================

def calcular_rama(p):

    rama = np.full(
        (len(presiones), 6),
        np.nan
    )

    x0 = condiciones_iniciales(p)

    xe_basal = hallar_equilibrio(
        p, P_basal, x0
    )

    if xe_basal is None:
        raise RuntimeError(
            "No se encontro equilibrio basal."
        )

    i_basal = np.argmin(
        np.abs(presiones - P_basal)
    )

    rama[i_basal] = xe_basal

    # Barrido descendente
    x_estimado = xe_basal.copy()

    for i in range(i_basal - 1, -1, -1):

        xe = hallar_equilibrio(
            p,
            presiones[i],
            x_estimado
        )

        if xe is not None:
            rama[i] = xe
            x_estimado = xe.copy()

    # Barrido ascendente
    x_estimado = xe_basal.copy()

    for i in range(i_basal + 1, len(presiones)):

        xe = hallar_equilibrio(
            p,
            presiones[i],
            x_estimado
        )

        if xe is not None:
            rama[i] = xe
            x_estimado = xe.copy()

    return rama

# =====================================
#      Perturbaciones iniciales
# =====================================

def generar_perturbaciones(xe):

    condiciones = []

    for signo in [-1, 1]:

        dW = signo * 5.0
        dVven = signo * 0.15
        dVtot = signo * 0.5
        dVsas = dVtot - dW - dVven

        x_ini = xe.copy()

        x_ini[2] += dW
        x_ini[3] += dVven
        x_ini[4] += dVsas

        condiciones.append(x_ini)

    return condiciones

# =====================================
#       Integracion de trayectorias
# =====================================

def integrar(p, presion, x_ini):

    entrada = crear_entrada(
        presion, presion, 10
    )

    def evento_volumen(t, x):
        return np.min(x)

    evento_volumen.terminal = True
    evento_volumen.direction = -1

    def evento_tension(t, x):
        z = variables_algebraicas(t, x, p, entrada)
        return z["T"]

    evento_tension.terminal = True
    evento_tension.direction = -1

    try:

        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise"
        ):

            if not admisible(x_ini, p, entrada):
                return None

            sol = solve_ivp(
                lambda t, x: modelo(
                    t, x, p, entrada
                ),
                (0, t_final),
                x_ini,
                t_eval=t_eval,
                method="Radau",
                rtol=1e-7,
                atol=1e-9,
                max_step=5,
                events=[evento_volumen, evento_tension]
            )

            if (
                sol.success
                and sol.status == 0
                and np.all(np.isfinite(sol.y))
            ):

                # Verificacion punto a punto
                for col in range(sol.y.shape[1]):
                    if not admisible(sol.y[:, col], p, entrada):
                        return None

                return sol.y

    except (
        FloatingPointError,
        np.linalg.LinAlgError
    ):
        pass

    return None

# =====================================
#     Proyeccion de salidas algebraicas
# =====================================

def salida_presiones_equilibrio(x, p, presion):

    entrada = crear_entrada(
        presion, presion, 10
    )

    z = variables_algebraicas(
        0, x, p, entrada
    )

    return np.array([
        z["pbar"],
        z["Psas"],
        z["Pven"]
    ])

def proyectar_rama_presiones(rama, p):

    salidas = np.full(
        (len(presiones), 3),
        np.nan
    )

    for i, x in enumerate(rama):

        if not np.all(np.isfinite(x)):
            continue

        try:
            salidas[i, :] = salida_presiones_equilibrio(
                x, p, presiones[i]
            )
        except Exception:
            pass

    return salidas

def proyectar_trayectoria_presiones(Y, p, presion):

    Z = np.full(
        (3, Y.shape[1]),
        np.nan
    )

    entrada = crear_entrada(
        presion, presion, 10
    )

    for j in range(Y.shape[1]):

        z = variables_algebraicas(
            0, Y[:, j], p, entrada
        )

        Z[:, j] = [
            z["pbar"],
            z["Psas"],
            z["Pven"]
        ]

    return Z

# =====================================
#     Calculo de los tres escenarios
# =====================================

resultados = []

for nombre, p in configuraciones:

    print("\n" + "=" * 70)
    print(f"Escenario: {nombre}")
    print("=" * 70)

    rama = calcular_rama(p)

    n_validos = np.sum(
        np.all(np.isfinite(rama), axis=1)
    )

    print(
        f"Equilibrios admisibles: "
        f"{n_validos}/{len(presiones)}"
    )

    seleccionados = []
    trayectorias = []

    for presion in P_seleccionadas:

        i = np.argmin(
            np.abs(presiones - presion)
        )

        xe = rama[i].copy()

        if not np.all(np.isfinite(xe)):
            print(
                f"No se encontro equilibrio admisible "
                f"para {presion} mmHg"
            )
            continue

        ze = salida_presiones_equilibrio(
            xe, p, presion
        )

        seleccionados.append({
            "presion": presion,
            "xe": xe,
            "ze": ze
        })

        condiciones = generar_perturbaciones(xe)

        for j, x_ini in enumerate(condiciones):

            print(
                f"Integrando {nombre} | "
                f"Pao={presion} mmHg | "
                f"Trayectoria {j+1}"
            )

            Y = integrar(
                p, presion, x_ini
            )

            if Y is None:
                print("  -> Trayectoria rechazada")
                continue

            error_final = np.max(
                np.abs((Y[:, -1] - xe) / xe)
            )

            Zpres = proyectar_trayectoria_presiones(
                Y, p, presion
            )

            print(
                f"  -> Desviacion final: "
                f"{100*error_final:.6f} %"
            )

            trayectorias.append({
                "presion": presion,
                "id": j,
                "xe": xe,
                "Y": Y,
                "Zpres": Zpres
            })

    rama_pres = proyectar_rama_presiones(
        rama, p
    )

    resultados.append({
        "nombre": nombre,
        "parametros": p,
        "rama": rama,
        "rama_pres": rama_pres,
        "seleccionados": seleccionados,
        "trayectorias": trayectorias,
        "n_validos": n_validos
    })

# =====================================
#   Print lindo de puntos de equilibrio
# =====================================

print("\n" + "=" * 100)
print("PUNTOS DE EQUILIBRIO SELECCIONADOS")
print("=" * 100)

for res in resultados:

    print("\n" + "-" * 100)
    print(f"Escenario: {res['nombre']}")
    print("-" * 100)

    if len(res["seleccionados"]) == 0:
        print("No hay equilibrios seleccionados.")
        continue

    encabezado = (
        f"{'Pao':>8}"
        f"{'Va':>12}"
        f"{'Vv':>12}"
        f"{'W':>12}"
        f"{'Vven':>12}"
        f"{'Vsas':>12}"
        f"{'Ca':>12}"
        f"{'pbar':>12}"
        f"{'Psas':>12}"
        f"{'Pven':>12}"
    )
    print(encabezado)

    for sel in res["seleccionados"]:

        xe = sel["xe"]
        ze = sel["ze"]

        print(
            f"{sel['presion']:8.2f}"
            f"{xe[0]:12.4f}"
            f"{xe[1]:12.4f}"
            f"{xe[2]:12.4f}"
            f"{xe[3]:12.4f}"
            f"{xe[4]:12.4f}"
            f"{xe[5]:12.6f}"
            f"{ze[0]:12.4f}"
            f"{ze[1]:12.4f}"
            f"{ze[2]:12.4f}"
        )

# =====================================
#      Funcion generica de ploteo
# =====================================

def graficar_tres_paneles(
    resultados,
    titulo_general,
    nombre_archivo,
    obtener_rama_xyz,
    obtener_tray_xyz,
    obtener_sel_xyz,
    etiquetas_ejes
):

    # -----------------------------
    # Limites comunes globales
    # -----------------------------

    coords = []

    for res in resultados:

        rama_xyz = obtener_rama_xyz(res)

        validos = np.all(
            np.isfinite(rama_xyz),
            axis=1
        )

        if np.any(validos):
            coords.append(
                rama_xyz[validos].T
            )

        for tr in res["trayectorias"]:

            Txyz = obtener_tray_xyz(tr)

            validos_tr = np.all(
                np.isfinite(Txyz),
                axis=0
            )

            if np.any(validos_tr):
                coords.append(
                    Txyz[:, validos_tr]
                )

    coords = np.concatenate(
        coords,
        axis=1
    )

    mins = np.min(coords, axis=1)
    maxs = np.max(coords, axis=1)

    margen = 0.08 * np.maximum(
        maxs - mins,
        1e-6
    )

    limites = [
        (
            mins[i] - margen[i],
            maxs[i] + margen[i]
        )
        for i in range(3)
    ]

    # -----------------------------
    # Figura
    # -----------------------------

    fig = plt.figure(figsize=(18, 7))

    for k, res in enumerate(resultados, start=1):

        ax = fig.add_subplot(
            1, 3, k,
            projection="3d"
        )

        rama_xyz = obtener_rama_xyz(res)

        validos = np.all(
            np.isfinite(rama_xyz),
            axis=1
        )

        # Rama de equilibrios
        ax.plot(
            rama_xyz[validos, 0],
            rama_xyz[validos, 1],
            rama_xyz[validos, 2],
            color="red",
            linestyle="--",
            linewidth=2.0,
            alpha=0.90
        )

        ax.scatter(
            rama_xyz[validos, 0],
            rama_xyz[validos, 1],
            rama_xyz[validos, 2],
            color="red",
            s=7,
            alpha=0.45,
            depthshade=False
        )

        # Trayectorias
        for tr in res["trayectorias"]:

            xyz = obtener_tray_xyz(tr)

            validos_tr = np.all(
                np.isfinite(xyz),
                axis=0
            )

            if not np.any(validos_tr):
                continue

            xyz = xyz[:, validos_tr]

            color = COLORES[tr["presion"]]

            ax.plot(
                xyz[0, :],
                xyz[1, :],
                xyz[2, :],
                color=color,
                linewidth=2.6,
                alpha=0.95
            )

            # Estado inicial: cuadrado
            ax.scatter(
                xyz[0, 0],
                xyz[1, 0],
                xyz[2, 0],
                color=color,
                marker="s",
                s=85,
                edgecolors="black",
                linewidths=0.8,
                depthshade=False
            )

            ax.text(
                xyz[0, 0],
                xyz[1, 0],
                xyz[2, 0],
                " I",
                fontsize=8
            )

            # Estado final: X
            ax.scatter(
                xyz[0, -1],
                xyz[1, -1],
                xyz[2, -1],
                color=color,
                marker="x",
                s=95,
                linewidths=2.2,
                depthshade=False
            )

            ax.text(
                xyz[0, -1],
                xyz[1, -1],
                xyz[2, -1],
                " F",
                fontsize=8
            )

        # Equilibrios seleccionados
        for sel in res["seleccionados"]:

            xyz = obtener_sel_xyz(sel)

            ax.scatter(
                xyz[0],
                xyz[1],
                xyz[2],
                color="red",
                marker="X",
                s=140,
                edgecolors="black",
                linewidths=0.8,
                depthshade=False
            )

            ax.text(
                xyz[0],
                xyz[1],
                xyz[2],
                f" {sel['presion']} mmHg",
                fontsize=9,
                fontweight="bold"
            )

        ax.set_title(
            res["nombre"],
            fontsize=15,
            fontweight="bold",
            pad=18
        )

        ax.set_xlabel(
            etiquetas_ejes[0],
            labelpad=10
        )
        ax.set_ylabel(
            etiquetas_ejes[1],
            labelpad=10
        )
        ax.set_zlabel(
            etiquetas_ejes[2],
            labelpad=10
        )

        ax.set_xlim(limites[0])
        ax.set_ylim(limites[1])
        ax.set_zlim(limites[2])

        ax.view_init(
            elev=22,
            azim=-58
        )

        ax.set_box_aspect((1, 1, 1))
        ax.grid(True)

    # Leyendas
    leyenda_colores = [
        Line2D(
            [0], [0],
            color=COLORES[70],
            linewidth=2.6,
            label="Trayectorias a 70 mmHg"
        ),
        Line2D(
            [0], [0],
            color=COLORES[93],
            linewidth=2.6,
            label="Trayectorias a 93 mmHg"
        ),
        Line2D(
            [0], [0],
            color=COLORES[130],
            linewidth=2.6,
            label="Trayectorias a 130 mmHg"
        ),
        Line2D(
            [0], [0],
            color="red",
            linestyle="--",
            linewidth=2.0,
            label="Rama de equilibrios"
        )
    ]

    leyenda_marcadores = [
        Line2D(
            [0], [0],
            marker="s",
            color="black",
            linestyle="None",
            label="Estado inicial"
        ),
        Line2D(
            [0], [0],
            marker="x",
            color="black",
            linestyle="None",
            label="Estado final"
        ),
        Line2D(
            [0], [0],
            marker="X",
            color="red",
            markeredgecolor="black",
            linestyle="None",
            label="Equilibrio seleccionado"
        )
    ]

    fig.legend(
        handles=leyenda_colores,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=4,
        fontsize=10
    )

    fig.legend(
        handles=leyenda_marcadores,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        fontsize=10
    )

    fig.suptitle(
        titulo_general,
        fontsize=17,
        fontweight="bold",
        y=0.98
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.98,
        bottom=0.13,
        top=0.87,
        wspace=0.12
    )

    fig.savefig(
        CARPETA_IMAGENES / f"{nombre_archivo}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        CARPETA_IMAGENES / f"{nombre_archivo}.svg",
        bbox_inches="tight"
    )

    return fig

# =====================================
#   Figura 1: Proyeccion volumetrica
# =====================================

fig1 = graficar_tres_paneles(
    resultados=resultados,
    titulo_general=(
        "Ramas de equilibrio: redistribucion volumetrica intracraneal\n"
        "Barrido de presion arterial: 50-150 mmHg"
    ),
    nombre_archivo="Ramas_equilibrio_volumetrico_v04",
    obtener_rama_xyz=lambda res: res["rama"][:, [2, 3, 4]],
    obtener_tray_xyz=lambda tr: tr["Y"][[2, 3, 4], :],
    obtener_sel_xyz=lambda sel: sel["xe"][[2, 3, 4]],
    etiquetas_ejes=(
        "Volumen intersticial W [mL]",
        "Volumen ventricular Vven [mL]",
        "Volumen subaracnoideo Vsas [mL]"
    )
)

# =====================================
#   Figura 2: Proyeccion vascular
# =====================================

fig2 = graficar_tres_paneles(
    resultados=resultados,
    titulo_general=(
        "Ramas de equilibrio: dinamica vascular y autoregulacion cerebral\n"
        "Barrido de presion arterial: 50-150 mmHg"
    ),
    nombre_archivo="Ramas_equilibrio_vascular_v04",
    obtener_rama_xyz=lambda res: res["rama"][:, [0, 1, 5]],
    obtener_tray_xyz=lambda tr: tr["Y"][[0, 1, 5], :],
    obtener_sel_xyz=lambda sel: sel["xe"][[0, 1, 5]],
    etiquetas_ejes=(
        "Volumen arterial Va [mL]",
        "Volumen venoso Vv [mL]",
        "Distensibilidad Ca [mL/mmHg]"
    )
)

# =====================================
#   Figura 3: Presiones intracraneales
# =====================================

fig3 = graficar_tres_paneles(
    resultados=resultados,
    titulo_general=(
        "Ramas de equilibrio: presiones intracraneales\n"
        "Barrido de presion arterial: 50-150 mmHg"
    ),
    nombre_archivo="Ramas_equilibrio_presiones_v04",
    obtener_rama_xyz=lambda res: res["rama_pres"][:, [0, 1, 2]],
    obtener_tray_xyz=lambda tr: tr["Zpres"][[0, 1, 2], :],
    obtener_sel_xyz=lambda sel: sel["ze"][[0, 1, 2]],
    etiquetas_ejes=(
    "Presion intersticial media [mmHg]",
    "Presion subaracnoidea [mmHg]",
    "Presion ventricular [mmHg]"
)
)

plt.show()