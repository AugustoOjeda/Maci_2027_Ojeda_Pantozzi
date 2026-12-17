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
    variables_algebraicas,
    salidas,
    ESTADOS,
    SALIDAS
)
# =====================================
#       Configuracion general
# =====================================

P_min = 50
P_max = 150
P_basal = 93
Pss_basal = 7.4  # mmHg; segunda entrada mantenida constante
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

t_final = 1800  # minutos, de acuerdo con las unidades del modelo

t_eval = np.concatenate((
    [0.0],
    np.geomspace(1e-4, t_final, 900)
))

CARPETA_IMAGENES = Path("Imagenes_3D")
GRAFICAR_ESTADOS = True  # False: solo las tres figuras de salidas

SALIDAS_ESPERADAS = ("CBV", "VLCR", "VBR", "Vtot", "CBF", "PIC", "PPC", "Ca")
if tuple(SALIDAS) != SALIDAS_ESPERADAS:
    raise ValueError("Actualizar modelado_no_lineal.py a las salidas de la seccion 1.4.")

INDICE_SALIDA = {nombre: i for i, nombre in enumerate(SALIDAS)}
INDICE_ESTADO = {nombre: i for i, nombre in enumerate(ESTADOS)}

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
        presion, presion, 10, Pss0=Pss_basal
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
        (len(presiones), len(ESTADOS)),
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
        presion, presion, 10, Pss0=Pss_basal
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
#      Proyeccion de salidas: y=h(x,u)
# =====================================

def salida_equilibrio(x, p, presion):
    entrada = crear_entrada(presion, presion, 10, Pss0=Pss_basal)
    return salidas(0, x, p, entrada)


def proyectar_rama_salidas(rama, p):
    Z = np.full((len(presiones), len(SALIDAS)), np.nan)

    for i, x in enumerate(rama):
        if np.all(np.isfinite(x)):
            Z[i, :] = salida_equilibrio(x, p, presiones[i])

    return Z


def proyectar_trayectoria_salidas(Y, p, presion, tiempos):
    entrada = crear_entrada(presion, presion, 10, Pss0=Pss_basal)
    if len(tiempos) != Y.shape[1]:
        raise ValueError("Los tiempos deben coincidir con las columnas de Y.")

    return np.column_stack([
        salidas(t, x, p, entrada)
        for t, x in zip(tiempos, Y.T)
    ])


# =====================================
#     Calculo de los tres escenarios
# =====================================

def calcular_resultados():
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

            ze = salida_equilibrio(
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

                Z = proyectar_trayectoria_salidas(
                    Y, p, presion, t_eval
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
                    "Z": Z
                })

        rama_salidas = proyectar_rama_salidas(
            rama, p
        )

        resultados.append({
            "nombre": nombre,
            "parametros": p,
            "rama": rama,
            "rama_salidas": rama_salidas,
            "seleccionados": seleccionados,
            "trayectorias": trayectorias,
            "n_validos": n_validos
        })
    return resultados


# =====================================
#   Print lindo de puntos de equilibrio
# =====================================

def imprimir_equilibrios(resultados):
    print("\n" + "=" * 100)
    print("PUNTOS DE EQUILIBRIO SELECCIONADOS")
    print("=" * 100)

    for res in resultados:
        print(f"\nEscenario: {res['nombre']}")
        if not res["seleccionados"]:
            print("No hay equilibrios seleccionados.")
            continue

        # Dos tablas para evitar filas excesivamente anchas.
        for titulo, nombres, clave in (
            ("Estados", ESTADOS, "xe"),
            ("Salidas de la seccion 1.4", SALIDAS, "ze"),
        ):
            print(f"\n{titulo}")
            print(f"{'Pao':>10}" + "".join(f"{n:>12}" for n in nombres))
            for sel in res["seleccionados"]:
                print(f"{sel['presion']:10.2f}" + "".join(
                    f"{v:12.6f}" if n == "Ca" else f"{v:12.4f}"
                    for n, v in zip(nombres, sel[clave])
                ))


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

    if not coords:
        raise ValueError("No hay equilibrios ni trayectorias finitas para graficar.")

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
            1, len(resultados), k,
            projection="3d"
        )

        rama_xyz = obtener_rama_xyz(res)

        validos = np.all(
            np.isfinite(rama_xyz),
            axis=1
        )

        # Rama de equilibrios
        ax.plot(
            rama_xyz[:, 0],
            rama_xyz[:, 1],
            rama_xyz[:, 2],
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
#     Definicion de proyecciones 3D
# =====================================

ETIQUETAS_SALIDAS = {
    "CBV": "Volumen sanguineo CBV [mL]",
    "VLCR": "Volumen de LCR VLCR [mL]",
    "VBR": "Volumen encerrado por la pia VBR [mL]",
    "Vtot": "Volumen intracraneal total [mL]",
    "CBF": "Flujo sanguineo CBF [mL/min]",
    "PIC": "Presion intracraneal PIC [mmHg]",
    "PPC": "Presion de perfusion PPC [mmHg]",
    "Ca": "Distensibilidad Ca [mL/mmHg]",
}

ETIQUETAS_ESTADOS = {
    "Va": "Volumen arterial Va [mL]",
    "Vv": "Volumen venoso Vv [mL]",
    "W": "Volumen intersticial W [mL]",
    "Vven": "Volumen ventricular Vven [mL]",
    "Vsas": "Volumen subaracnoideo Vsas [mL]",
    "Ca": "Distensibilidad Ca [mL/mmHg]",
}


def graficar_proyeccion(resultados, variables, titulo, archivo, espacio="salidas"):
    if espacio == "salidas":
        indices = [INDICE_SALIDA[n] for n in variables]
        clave_rama, clave_tray, clave_sel = "rama_salidas", "Z", "ze"
        etiquetas = ETIQUETAS_SALIDAS
    elif espacio == "estados":
        indices = [INDICE_ESTADO[n] for n in variables]
        clave_rama, clave_tray, clave_sel = "rama", "Y", "xe"
        etiquetas = ETIQUETAS_ESTADOS
    else:
        raise ValueError("espacio debe ser 'salidas' o 'estados'.")

    return graficar_tres_paneles(
        resultados=resultados,
        titulo_general=(
            titulo + "\n"
            f"Barrido Pao: {P_min}-{P_max} mmHg | Pss: {Pss_basal} mmHg"
        ),
        nombre_archivo=archivo,
        obtener_rama_xyz=lambda res: res[clave_rama][:, indices],
        obtener_tray_xyz=lambda tr: tr[clave_tray][indices, :],
        obtener_sel_xyz=lambda sel: sel[clave_sel][indices],
        etiquetas_ejes=tuple(etiquetas[n] for n in variables),
    )


def main():
    CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)
    resultados = calcular_resultados()
    imprimir_equilibrios(resultados)

    # Tres proyecciones que cubren las ocho salidas definitivas.
    graficar_proyeccion(
        resultados, ("CBV", "VLCR", "VBR"),
        "Ramas de equilibrio: redistribucion volumetrica intracraneal",
        "Salidas_3D_volumetricas",
    )
    graficar_proyeccion(
        resultados, ("CBF", "PIC", "PPC"),
        "Ramas de equilibrio: hemodinamica cerebral",
        "Salidas_3D_hemodinamicas",
    )
    graficar_proyeccion(
        resultados, ("Vtot", "CBF", "Ca"),
        "Ramas de equilibrio: volumen total y autorregulacion",
        "Salidas_3D_autorregulacion",
    )

    # Proyecciones del estado original, utiles para analizar la dinamica.
    if GRAFICAR_ESTADOS:
        graficar_proyeccion(
            resultados, ("W", "Vven", "Vsas"),
            "Ramas de equilibrio: compartimentos liquidos",
            "Estados_3D_compartimentos", espacio="estados",
        )
        graficar_proyeccion(
            resultados, ("Va", "Vv", "Ca"),
            "Ramas de equilibrio: dinamica vascular y autorregulacion",
            "Estados_3D_vasculares", espacio="estados",
        )

    plt.show()
    return resultados


if __name__ == "__main__":
    main()
