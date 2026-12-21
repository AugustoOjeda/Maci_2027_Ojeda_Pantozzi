# -*- coding: utf-8 -*-
"""Ramas de equilibrio y trayectorias 3D del modelo intracraneal.
Autores: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin.

Las únicas salidas son CBV, VLCR, VBR y Vtot (ecuación 57).
Cada trayectoria parte de un equilibrio perturbado en los ESTADOS y se
integra con entradas constantes; las coordenadas 3D son proyecciones
del sistema de seis estados, no un sistema autónomo de tres dimensiones.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.integrate import solve_ivp

for ruta in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents):
    if (ruta / 'Codigos_generales' / 'parametros.py').is_file():
        sys.path.insert(0, str(ruta))
        break

from Codigos_generales.parametros import parametros, condiciones_iniciales
from Codigos_generales.modelado_no_lineal import (
    modelo, salidas, variables_algebraicas, entrada_constante, admisible,
    calcular_rama, extraer_rama, ESTADOS, SALIDAS, C,
    ETIQUETAS_ESTADOS, ETIQUETAS_SALIDAS, estado_referencia
)

# =====================================
#             Configuración
# =====================================
P_min, P_max, paso = 50., 150., .5
P_basal = None  # None: utilizar Pao0 de parametros.py
Pss_fija = None  # None: utilizar Pss0 de parametros.py
P_seleccionadas = [70., 93., 130.]
t_final = 1800.  # min, mismo horizonte de la versión anterior
N_MUESTRAS = 900
MAX_STEP = 5.  # min
CARPETA_IMAGENES = Path(__file__).resolve().parent / 'Imagenes_3D'
GUARDAR_FIGURAS = True
GRAFICAR_ESTADOS = True
GRAFICAR_RESPUESTA_TEMPORAL = True
PERTURBACION_VASCULAR = False  # activa otro par ± de perturbaciones

# Perturbación original: W, Vven y Vsas. Vsas compensa parte del cambio
# para imponer deliberadamente una variación total de ±0.5 mL.
DELTA_W = 5.0
DELTA_VVEN = .15
DELTA_VTOT = .5
DELTA_VA_VASCULAR = .25
DELTA_VV_VASCULAR = .5

if tuple(SALIDAS) != ('CBV', 'VLCR', 'VBR', 'Vtot') or C.shape != (4, 6):
    raise ValueError('Actualizar modelado_no_lineal.py a la ecuación (57).')

INDICE_ESTADO = {n: j for j, n in enumerate(ESTADOS)}
INDICE_SALIDA = {n: j for j, n in enumerate(SALIDAS)}


def configuraciones_modelo(p_base):
    # Modificaciones experimentales sobre la misma tabla, sin recalibración.
    # No interpretar estos escenarios como diagnósticos clínicos.
    return [
        ('Referencia', p_base),
        ('Ganancia autorregulatoria ×0.5', parametros(g=p_base['g'] *0.5)),
        ('Filtración capilar Kf ×1.5', parametros(Kf=p_base['Kf'] * 1.5)),
    ]


def generar_perturbaciones(xe):
    condiciones = []
    for signo in (-1, 1):
        dx = np.zeros(len(ESTADOS))
        dx[2] = signo * DELTA_W
        dx[3] = signo * DELTA_VVEN
        dx[4] = signo * DELTA_VTOT - dx[2] - dx[3]
        condiciones.append((f'Intersticial {"+" if signo > 0 else "-"}', xe + dx))
    if PERTURBACION_VASCULAR:
        for signo in (-1, 1):
            dx = np.zeros(len(ESTADOS))
            dx[0], dx[1] = signo * DELTA_VA_VASCULAR, signo * DELTA_VV_VASCULAR
            dx[4] = -dx[0] - dx[1]  # perturbación vascular a Vtot constante
            condiciones.append((f'Vascular {"+" if signo > 0 else "-"}', xe + dx))
    return condiciones


def integrar(p, Pao, Pss, x_ini):
    """Integración rígida con muestra logarítmica y controles de dominio.

    Devuelve solo el tramo admisible, con el estado de la integración:
    completa, detenida por dominio o incompleta. No confunde una trayectoria
    detenida antes de t_final con convergencia al equilibrio.
    """
    if not (t_final > 0 and MAX_STEP > 0 and N_MUESTRAS >= 2):
        raise ValueError('Revisar la configuración temporal.')
    u = entrada_constante(Pao, Pss)
    x_ref = estado_referencia(p)

    def evento_volumen(t, x):
        # Detener antes de una singularidad por volumen/compliance nulos.
        return np.min(x / x_ref) - 1e-8

    def evento_tension(t, x):
        return variables_algebraicas(t, x, p, u)['T']

    for evento in (evento_volumen, evento_tension):
        evento.terminal = True
        evento.direction = -1

    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            if np.any(x_ini <= 0) or not admisible(x_ini, variables_algebraicas(0, x_ini, p, u)):
                return None, 'Condición inicial fuera del dominio'
            inicio = min(1e-4, t_final / 100)
            t_eval = np.r_[0., np.geomspace(inicio, t_final, N_MUESTRAS)]
            # Integración de los seis estados; no integrar el espacio de salidas.
            sol = solve_ivp(lambda t, x: modelo(t, x, p, u), (0., t_final),
                            x_ini, t_eval=t_eval, method='Radau', rtol=1e-7,
                            atol=1e-9, max_step=MAX_STEP,
                            events=(evento_volumen, evento_tension))
            n_validos = 0
            for j, (t, x) in enumerate(zip(sol.t, sol.y.T)):
                if np.any(x <= 0):
                    break
                if not admisible(x, variables_algebraicas(t, x, p, u)):
                    break
                n_validos = j + 1
            if n_validos < 2:
                return None, f'Sin tramo admisible suficiente ({sol.message})'
            t = sol.t[:n_validos]
            X = sol.y[:, :n_validos]
            completa = bool(sol.success and sol.status == 0 and n_validos == len(sol.t)
                            and np.isclose(t[-1], t_final))
            estado = ('COMPLETA' if completa else
                      'DETENIDA POR DOMINIO' if sol.status == 1 or n_validos < len(sol.t)
                      else 'INCOMPLETA')
            return {'t': t, 'X': X, 'Y': salidas(t, X, p, u),
                    'completa': completa, 'estado': estado}, str(sol.message)
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError, ValueError) as exc:
        return None, str(exc)


def calcular_resultados():
    p_base = parametros()
    P0 = float(p_base['Pao0'] if P_basal is None else P_basal)
    Ps = float(p_base['Pss0'] if Pss_fija is None else Pss_fija)
    seleccion = sorted(set(float(q) for q in P_seleccionadas))
    if not (P_min <= P0 <= P_max and paso > 0 and P_min < P_max):
        raise ValueError('Revisar límites, paso y presión basal.')
    if any(not P_min <= q <= P_max for q in seleccion):
        raise ValueError('Las presiones seleccionadas deben estar dentro del barrido.')
    grilla = np.unique(np.round(np.r_[np.arange(P_min, P_max, paso),
                                     P_max, P0, seleccion], 10))
    resultados = []
    for nombre, p in configuraciones_modelo(p_base):
        print(f'\n=== {nombre} | Pss={Ps:g} mmHg ===')
        try:
            rama = calcular_rama(p, grilla, P0, Ps, condiciones_iniciales(p))
        except RuntimeError as exc:
            if not resultados:
                raise
            print(f'Escenario omitido: {exc}')
            continue
        Pao, X, Y, _ = extraer_rama(rama)
        print(f"Equilibrios admisibles: {sum(r['admisible'] for r in rama)}/{len(rama)}")
        seleccionados, trayectorias = [], []
        for r in rama:
            P = r['Pao']
            if not any(np.isclose(P, q, atol=1e-9, rtol=0) for q in seleccion):
                continue
            if not r['admisible']:
                print(f'Pao={P:g}: equilibrio no admisible ({r["estado"]})')
                continue
            xe, ye = r['Xe'], r['Ye']
            seleccionados.append({'presion': P, 'xe': xe, 'ye': ye})
            for perturbacion, xi in generar_perturbaciones(xe):
                tr, mensaje = integrar(p, P, Ps, xi)
                if tr is None:
                    print(f'  {P:g} mmHg | {perturbacion}: RECHAZADA | {mensaje}')
                    continue
                tr.update(presion=P, perturbacion=perturbacion, xe=xe, ye=ye)
                tr['error_final'] = np.max(np.abs((tr['X'][:, -1] - xe) / xe))
                trayectorias.append(tr)
                print(f"  {P:g} mmHg | {perturbacion}: {tr['estado']} "
                      f"| t={tr['t'][-1]:g} min | error relativo final en x="
                      f"{100 * tr['error_final']:.6g}%")
        resultados.append(dict(nombre=nombre, P0=P0, Ps=Ps, presiones=Pao,
                                X=X, Y=Y, seleccionados=seleccionados,
                                trayectorias=trayectorias))
    return resultados


def imprimir_equilibrios(resultados):
    for res in resultados:
        print(f'\n{res["nombre"]}')
        print(f'{"Pao [mmHg]":>12}' + ''.join(f'{n+" [mL]":>16}' for n in SALIDAS))
        for r in res['seleccionados']:
            print(f"{r['presion']:12.2f}" + ''.join(f'{v:16.5f}' for v in r['ye']))


def guardar_figura(fig, nombre):
    if GUARDAR_FIGURAS:
        CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'svg'):
            fig.savefig(CARPETA_IMAGENES / f'{nombre}.{ext}', dpi=300, bbox_inches='tight')


def graficar_proyeccion(resultados, variables, titulo, archivo, espacio='salidas'):
    """Mismas escalas para todos los escenarios; colores por presión.
    Rombo: equilibrio. Cuadrado: inicio. Cruz: final del tramo integrado.
    """
    es_salida = espacio == 'salidas'
    indices = [ (INDICE_SALIDA if es_salida else INDICE_ESTADO)[n] for n in variables]
    clave, clave_e = ('Y', 'ye') if es_salida else ('X', 'xe')
    etiquetas = ETIQUETAS_SALIDAS if es_salida else ETIQUETAS_ESTADOS
    presiones = sorted({s['presion'] for r in resultados for s in r['seleccionados']})
    colores = {P: plt.get_cmap('tab10')(j % 10) for j, P in enumerate(presiones)}

    # Límites globales por coordenada, incluyendo los transitorios.
    coords = []
    for r in resultados:
        coords.append(r[clave][:, indices])
        coords.extend(tr[clave][indices, :].T for tr in r['trayectorias'])
    coords = np.concatenate(coords, axis=0)
    coords = coords[np.all(np.isfinite(coords), axis=1)]
    if not len(coords):
        raise RuntimeError('No hay coordenadas finitas para la proyección.')
    mn, mx = coords.min(axis=0), coords.max(axis=0)
    margen = .07 * np.maximum(mx - mn, 1e-6)
    fig = plt.figure(figsize=(6.1 * len(resultados), 6.7))

    for k, r in enumerate(resultados, 1):
        ax = fig.add_subplot(1, len(resultados), k, projection='3d')
        rama = r[clave][:, indices]
        ax.plot(*rama.T, color='#b64139', ls='--', lw=2, zorder=2)
        validos = np.all(np.isfinite(rama), axis=1)
        ax.scatter(*rama[validos].T, color='#b64139', s=6, alpha=.4, depthshade=False)
        for tr in r['trayectorias']:
            xyz = tr[clave][indices, :]
            color = colores[tr['presion']]
            estilo = '-' if tr['perturbacion'].endswith('+') else ':'
            ax.plot(*xyz, color=color, ls=estilo, lw=2.2)
            ax.scatter(*xyz[:, 0], marker='s', s=40, color=color, edgecolors='black',
                       linewidths=.5, depthshade=False)
            ax.scatter(*xyz[:, -1], marker='x' if tr['completa'] else '^',
                       color=color, s=48, linewidths=1.6, depthshade=False)
        for sel in r['seleccionados']:
            xyz = sel[clave_e][indices]
            ax.scatter(*xyz, marker='D', color='#b64139', edgecolors='black', s=60,
                       linewidths=.7, depthshade=False)
            ax.text(*xyz, f"  {sel['presion']:g}", fontsize=9, color='#692927')
        ax.set_title(r['nombre'], fontsize=12, fontweight='bold', pad=12)
        setters = (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel)
        for set_label, n in zip(setters, variables):
            set_label(f"{n} [{etiquetas[n][1]}]", labelpad=10)
        ax.set_xlim(mn[0]-margen[0], mx[0]+margen[0])
        ax.set_ylim(mn[1]-margen[1], mx[1]+margen[1])
        ax.set_zlim(mn[2]-margen[2], mx[2]+margen[2])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.get_major_formatter().set_useOffset(False)
            axis.set_major_locator(MaxNLocator(5))
        ax.view_init(elev=25, azim=35)
        ax.set_box_aspect((1, 1, .85))
        ax.grid(alpha=.2)

    handles = [Line2D([0], [0], color='#b64139', ls='--', lw=2, label='Rama de equilibrios')]
    handles += [Line2D([0], [0], color=c, lw=2, label=f'Pao = {P:g} mmHg') for P, c in colores.items()]
    handles += [
        Line2D([0], [0], color='0.3', ls='-', label='Perturbación +'),
        Line2D([0], [0], color='0.3', ls=':', label='Perturbación −'),
        Line2D([0], [0], marker='s', color='0.3', ls='', label='Inicio'),
        Line2D([0], [0], marker='x', color='0.3', ls='', label='Final completo'),
        Line2D([0], [0], marker='D', color='#b64139', ls='', label='Equilibrio'),
    ]
    if any(not tr['completa'] for r in resultados for tr in r['trayectorias']):
        handles.append(Line2D([0], [0], marker='^', color='0.3', ls='', label='Tramo incompleto'))
    fig.legend(handles=handles, loc='lower center', ncol=min(5, len(handles)),
               frameon=False, fontsize=9, bbox_to_anchor=(.5, .015))
    fig.suptitle(f'{titulo}\nBarrido de Pao: {P_min:g}–{P_max:g} mmHg '
                 f'| Pss = {resultados[0]["Ps"]:g} mmHg',
                 fontsize=15, fontweight='bold', y=.97)
    fig.subplots_adjust(top=.81, bottom=.16, left=.025, right=.96, wspace=.12)
    guardar_figura(fig, archivo)
    return fig


def graficar_respuesta_temporal(resultados):
    """Detalle temporal de Δy respecto a SU equilibrio para Pao basal."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    P0 = resultados[0]['P0']
    hay_datos = False
    for k, r in enumerate(resultados):
        color = plt.get_cmap('tab10')(k)
        for tr in r['trayectorias']:
            if not np.isclose(tr['presion'], P0, atol=1e-9, rtol=0):
                continue
            hay_datos = True
            delta = tr['Y'] - tr['ye'][:, None]
            for j, nombre in enumerate(SALIDAS):
                g = ax.flat[j]
                g.plot(tr['t'], delta[j], color=color, lw=1.6,
                       ls='-' if tr['perturbacion'].endswith('+') else ':',
                       label=f"{r['nombre']} | {tr['perturbacion']}")
    if not hay_datos:
        plt.close(fig)
        print('Respuesta temporal no generada: agregar Pao basal a P_seleccionadas.')
        return None
    for j, nombre in enumerate(SALIDAS):
        g = ax.flat[j]
        g.set_title(ETIQUETAS_SALIDAS[nombre][0], fontsize=11)
        g.set_ylabel(f'Δ{nombre} [mL]')
        g.set_xlabel('Tiempo [min]')
        g.set_xscale('symlog', linthresh=.01)
        g.axhline(0, color='0.45', lw=.7, ls='--')
        g.grid(alpha=.25)
    handles, labels = ax.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f'Respuesta a perturbaciones respecto del equilibrio propio | Pao = {P0:g} mmHg',
                 fontsize=14, fontweight='bold')
    fig.tight_layout(rect=(0, .12 if len(handles) > 6 else .085, 1, .94))
    guardar_figura(fig, 'Respuesta_temporal_salidas')
    return fig


def main(mostrar=True):
    resultados = calcular_resultados()
    imprimir_equilibrios(resultados)
    graficar_proyeccion(resultados, ('CBV', 'VLCR', 'VBR'),
                        'Redistribución volumétrica intracraneal', 'Salidas_3D_redistribucion')
    graficar_proyeccion(resultados, ('VLCR', 'VBR', 'Vtot'),
                        'LCR, volumen cerebral y volumen intracraneal total', 'Salidas_3D_volumen_total')
    if GRAFICAR_ESTADOS:
        graficar_proyeccion(resultados, ('W', 'Vven', 'Vsas'),
                            'Compartimentos líquidos', 'Estados_3D_compartimentos', 'estados')
        graficar_proyeccion(resultados, ('Va', 'Vv', 'Ca'),
                            'Dinámica vascular y autorregulación', 'Estados_3D_vasculares', 'estados')
    if GRAFICAR_RESPUESTA_TEMPORAL:
        graficar_respuesta_temporal(resultados)
    if mostrar:
        plt.show()
    return resultados


if __name__ == '__main__':
    main()
