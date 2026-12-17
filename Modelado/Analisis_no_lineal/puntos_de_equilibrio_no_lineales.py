# -*- coding: utf-8 -*-
"""Modelo dinámico y análisis de estabilidad de la distribución volumétrica
intracraneal y su interacción con la hemodinámica cerebral.

Búsqueda de puntos de equilibrio y análisis de las ocho salidas (sección 1.4).
Autores: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

# Compatible con un script ubicado en la raíz o en una subcarpeta del proyecto.
for ruta in (Path(__file__).resolve().parent,
             Path(__file__).resolve().parent.parent):
    if (ruta / 'Codigos_generales').is_dir() and str(ruta) not in sys.path:
        sys.path.insert(0, str(ruta))

from Codigos_generales.parametros import parametros, condiciones_iniciales
from Codigos_generales.modelado_no_lineal import (
    modelo, crear_entrada, variables_algebraicas, salidas, ESTADOS, SALIDAS
)

# =====================================
#         Configuración general
# =====================================

P_min, P_max, P_basal = 50, 150, 93
Pss_basal = 7.4  # mmHg: entrada constante durante el barrido
paso = 0.5
TOL_RESIDUO = 1e-8  # residuo normalizado, adimensional
TOL_ROOT = 1e-10
P_seleccionadas = [93, 70, 130]
FACTORES_KF = [1.0, 0.75, 0.50, 0.25]

# Por defecto se conserva el barrido completo del modelo de referencia.
# Activar para comparar además los cuatro valores de Kf en todo el intervalo.
BARRER_TODAS_CONFIGURACIONES = False
GRAFICAR_ESTADOS = True
GRAFICAR_DIAGNOSTICOS = False
GUARDAR_FIGURAS = True
CARPETA_IMAGENES = Path('Imagenes_equilibrio')

PARAMETROS_REQUERIDOS = [
    'Va0', 'Vv0', 'Vc0', 'W0', 'Vven0', 'Vsas0', 'Vcel', 'VBR0',
    'Psas0', 'kE', 'a', 'b', 'G', 'M', 'alpha', 'pbar0', 'Pv0', 'Cv',
    'Gamma', 'kstretch', 'Ae', 'k0', 'Gep0', 'Gpi0', 'Ra', 'Rpre0',
    'Rpost', 'Rb', 'Rout', 'Kf', 'Omega', 'If', 'Qn', 'Can', 'Ad',
    'Ac', 'g', 'tau'
]

SALIDAS_ESPERADAS = ('CBV', 'VLCR', 'VBR', 'Vtot', 'CBF', 'PIC', 'PPC', 'Ca')
if tuple(SALIDAS) != SALIDAS_ESPERADAS:
    raise ValueError('Actualizar modelado_no_lineal.py a la sección 1.4 del PDF.')

ETIQUETAS_SALIDAS = {
    'CBV': ('Volumen sanguíneo cerebral (CBV)', 'mL'),
    'VLCR': ('Volumen total de LCR', 'mL'),
    'VBR': ('Volumen encerrado por la superficie pial', 'mL'),
    'Vtot': ('Volumen intracraneal total', 'mL'),
    'CBF': ('Flujo sanguíneo cerebral (CBF)', 'mL/min'),
    'PIC': ('Presión intracraneal (PIC)', 'mmHg'),
    'PPC': ('Presión de perfusión cerebral (PPC)', 'mmHg'),
    'Ca': ('Distensibilidad arterial-arteriolar', 'mL/mmHg')
}
ETIQUETAS_ESTADOS = {
    'Va': ('Volumen arterial-arteriolar', 'mL'),
    'Vv': ('Volumen venoso-venular', 'mL'),
    'W': ('Volumen intersticial', 'mL'),
    'Vven': ('Volumen ventricular', 'mL'),
    'Vsas': ('Volumen subaracnoideo', 'mL'),
    'Ca': ETIQUETAS_SALIDAS['Ca']
}

# Magnitudes auxiliares, no pertenecen al vector de salidas de la sección 1.4.
DIAGNOSTICOS = ('Pa', 'Pc', 'Pv', 'pbar', 'Psas', 'Pven', 'Sbar', 'Si',
                'T', 'Jf', 'Qep', 'Qbf', 'Qven', 'Qout', 'Rven', 'phi',
                'delta_Vtot')

# =====================================
#        Búsqueda de equilibrio
# =====================================

def validar_parametros(p):
    faltantes = [n for n in PARAMETROS_REQUERIDOS if n not in p]
    if faltantes:
        raise ValueError('Faltan parámetros: ' + ', '.join(faltantes))


def entrada_constante(presion):
    return crear_entrada(presion, presion, 10, Pss0=Pss_basal)


def escalas_residuos(p):
    escalas = np.array([p['Qn'], p['Qn'], p['If'], p['If'], p['If'],
                        p['Can'] / p['tau']], dtype=float)
    if not np.all(np.isfinite(escalas)) or np.any(escalas <= 0):
        raise ValueError('Las escalas de residuos deben ser positivas y finitas.')
    return escalas


def admisible(x, z):
    """Restricciones básicas del modelo, no criterio de estabilidad."""
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        return False
    if not all(np.isfinite(z[k]) for k in ('T', 'kh', 'Gep', 'Gpi', 'phi', 'Ri', 'Re')):
        return False
    return (z['T'] > 0 and z['kh'] > 0 and z['Gep'] > 0 and z['Gpi'] > 0
            and 0 < z['phi'] < 1 and 0 < z['Ri'] < z['Re'])


def hallar_equilibrio(p, presion, x_estimado):
    """Resuelve f(x,u)=0 en coordenadas y residuos normalizados."""
    entrada = entrada_constante(presion)
    x_ref = np.asarray(condiciones_iniciales(p), dtype=float)
    escalas = escalas_residuos(p)
    if x_ref.shape != (len(ESTADOS),) or not np.all(np.isfinite(x_ref)) or np.any(x_ref <= 0):
        raise ValueError('Las condiciones de referencia deben ser positivas y finitas.')

    r = {'Pao': float(presion), 'Pss': Pss_basal,
         'Xe': np.full(len(ESTADOS), np.nan),
         'Ye': np.full(len(SALIDAS), np.nan),
         'auxiliares': {}, 'residuo': np.inf, 'convergencia': False,
         'raiz_valida': False, 'admisible': False, 'estado': 'FALLO NUMERICO',
         'mensaje': ''}

    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            sol = root(lambda q: modelo(0, q * x_ref, p, entrada) / escalas,
                       np.asarray(x_estimado, dtype=float) / x_ref, tol=TOL_ROOT)
            xe = sol.x * x_ref
            residuo = float(np.max(np.abs(sol.fun)))
            r.update(Xe=xe, residuo=residuo, convergencia=bool(sol.success),
                     mensaje=str(sol.message))
            r['raiz_valida'] = bool(sol.success and np.all(np.isfinite(xe))
                                    and np.isfinite(residuo) and residuo <= TOL_RESIDUO)
            if not r['raiz_valida']:
                return r
            if np.any(xe <= 0):
                r['estado'] = 'NO ADMISIBLE'
                return r
            z = variables_algebraicas(0, xe, p, entrada)
            if not admisible(xe, z):
                r['estado'] = 'NO ADMISIBLE'
                return r

            # La definición de las ocho salidas reside exclusivamente en el modelo.
            ye = np.asarray(salidas(0, xe, p, entrada), dtype=float)
            if ye.shape != (len(SALIDAS),):
                raise ValueError('La función salidas() no devuelve ocho componentes.')
            if not np.all(np.isfinite(ye)):
                r['mensaje'] = 'Salidas no finitas'
                return r
            r.update(Ye=ye, auxiliares={k: z[k] for k in DIAGNOSTICOS},
                     admisible=True, estado='ADMISIBLE')
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
        r['mensaje'] = str(exc)
    return r


def calcular_rama(p):
    """Continuación simple desde un equilibrio basal, hacia ambos extremos."""
    basal = hallar_equilibrio(p, P_basal, condiciones_iniciales(p))
    if not basal['admisible']:
        raise RuntimeError(f"No se obtuvo un equilibrio basal admisible: {basal['estado']}; "
                           f"residuo={basal['residuo']:.3e}; {basal['mensaje']}")
    descendente = np.linspace(P_basal, P_min, round((P_basal-P_min)/paso)+1)[1:]
    ascendente = np.linspace(P_basal, P_max, round((P_max-P_basal)/paso)+1)[1:]
    resultados = [basal]
    for barrido in (descendente, ascendente):
        x_estimado = basal['Xe'].copy()
        for presion in barrido:
            r = hallar_equilibrio(p, presion, x_estimado)
            resultados.append(r)
            # No usar soluciones fallidas o no admisibles como semillas.
            if r['admisible']:
                x_estimado = r['Xe'].copy()
    return sorted(resultados, key=lambda r: r['Pao'])


# =====================================
#        Presentación de resultados
# =====================================

def imprimir_equilibrio(r, factor, p):
    print('\n' + '=' * 65)
    print(f"Pao={r['Pao']:.2f} mmHg | Pss={r['Pss']:.2f} mmHg | Kf/Kf0={factor:.2f}")
    print(f"Kf={p['Kf']:.8g} | {r['estado']} | residuo normalizado={r['residuo']:.3e}")
    if not r['admisible']:
        print(r['mensaje'])
        if r['raiz_valida']:
            print('Raíz candidata (no aceptada):', r['Xe'])
        return
    print('ESTADOS DE EQUILIBRIO')
    for nombre, valor in zip(ESTADOS, r['Xe']):
        print(f'{nombre:>6s} = {valor:12.6f} {ETIQUETAS_ESTADOS[nombre][1]}')
    print('SALIDAS DE EQUILIBRIO')
    for nombre, valor in zip(SALIDAS, r['Ye']):
        print(f'{nombre:>6s} = {valor:12.6f} {ETIQUETAS_SALIDAS[nombre][1]}')


def resumen_barrido(rama, factor):
    print('\n' + '=' * 65)
    print(f'RESUMEN DEL BARRIDO | Kf/Kf0={factor:.2f}')
    print('Experimentos:', len(rama))
    for estado in ('ADMISIBLE', 'NO ADMISIBLE', 'FALLO NUMERICO'):
        print(f'{estado}: {sum(r["estado"] == estado for r in rama)}')
    validas = [r['Pao'] for r in rama if r['admisible']]
    if validas:
        print(f'Extremos de presiones con equilibrio admisible encontrado: '
              f'{min(validas):.2f} a {max(validas):.2f} mmHg')
    for r in rama:
        if r['estado'] == 'NO ADMISIBLE':
            print(f"No admisible a Pao={r['Pao']:.2f} mmHg: {r['Xe']}")


def extraer_datos(rama):
    Pao = np.array([r['Pao'] for r in rama])
    X = np.full((len(rama), len(ESTADOS)), np.nan)
    Y = np.full((len(rama), len(SALIDAS)), np.nan)
    Z = {nombre: np.full(len(rama), np.nan) for nombre in DIAGNOSTICOS}
    for i, r in enumerate(rama):
        if r['admisible']:
            X[i], Y[i] = r['Xe'], r['Ye']
            for nombre in DIAGNOSTICOS:
                Z[nombre][i] = r['auxiliares'][nombre]
    # NaN deja discontinuidades visibles donde no se obtuvo una raíz admisible.
    return Pao, X, Y, Z


# =====================================
#                 Gráficos
# =====================================

def finalizar_figura(fig, ejes, titulo, nombre, ramas):
    for ax in np.asarray(ejes).flat:
        ax.axvline(P_basal, color='gray', linestyle='--', alpha=0.65)
        ax.set_xlabel('Pao [mmHg]')
        ax.grid(alpha=0.3)
        if len(ramas) > 1:
            ax.legend(fontsize=8)
    fig.suptitle(titulo + f' | Pss = {Pss_basal:g} mmHg', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if GUARDAR_FIGURAS:
        CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)
        fig.savefig(CARPETA_IMAGENES / f'{nombre}.png', dpi=300, bbox_inches='tight')
        fig.savefig(CARPETA_IMAGENES / f'{nombre}.svg', bbox_inches='tight')
    return fig


def graficar_salidas(ramas, p_base):
    fig, ax = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    for j, nombre in enumerate(SALIDAS):
        grafico = ax.flat[j]
        for factor, (Pao, X, Y, Z) in ramas.items():
            grafico.plot(Pao, Y[:, j], label=f'Kf/Kf0 = {factor:.2f}')
        if nombre == 'CBF':
            grafico.axhline(p_base['Qn'], linestyle=':', color='black', label='Flujo de referencia')
            grafico.legend(fontsize=8)
        titulo, unidad = ETIQUETAS_SALIDAS[nombre]
        grafico.set_title(titulo, fontsize=11, wrap=True)
        grafico.set_ylabel(f'{nombre} [{unidad}]')
    return finalizar_figura(fig, ax, 'Salidas del modelo en equilibrio', 'Salidas_equilibrio', ramas)


def graficar_estados(ramas):
    fig, ax = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for j, nombre in enumerate(ESTADOS):
        grafico = ax.flat[j]
        for factor, (Pao, X, Y, Z) in ramas.items():
            grafico.plot(Pao, X[:, j], label=f'Kf/Kf0 = {factor:.2f}')
        titulo, unidad = ETIQUETAS_ESTADOS[nombre]
        grafico.set_title(titulo)
        grafico.set_ylabel(f'{nombre} [{unidad}]')
    return finalizar_figura(fig, ax, 'Variables de estado en equilibrio', 'Estados_equilibrio', ramas)


def graficar_diagnosticos(ramas):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    grupos = [
        (('Pa', 'Pc', 'Pv'), 'Presiones vasculares', 'mmHg'),
        (('pbar', 'Psas', 'Pven'), 'Presiones intracraneales', 'mmHg'),
        (('Sbar', 'Si'), 'Tensiones mecánicas', 'mmHg'),
        (('T',), 'Tensión ependimaria', 'N/m'),
        (('Jf', 'Qep', 'Qbf'), 'Circulación intersticial', 'mL/min'),
        (('delta_Vtot',), 'Variación volumétrica total', 'mL')
    ]
    for grafico, (nombres, titulo, unidad) in zip(ax.flat, grupos):
        for factor, (Pao, X, Y, Z) in ramas.items():
            for nombre in nombres:
                grafico.plot(Pao, Z[nombre], label=f'{nombre} | Kf/Kf0={factor:.2f}')
        if nombres == ('T',):
            grafico.axhline(0, color='black', linewidth=1)
        grafico.set_title(titulo)
        grafico.set_ylabel(unidad)
        grafico.legend(fontsize=8)
    return finalizar_figura(fig, ax, 'Magnitudes auxiliares en equilibrio', 'Diagnosticos_equilibrio', ramas)


# =====================================
#             Ejecución principal
# =====================================

def main():
    p_base = parametros()
    validar_parametros(p_base)
    configuraciones = {1.0: p_base}
    configuraciones.update({factor: parametros(Kf=p_base['Kf'] * factor)
                            for factor in FACTORES_KF if factor != 1.0})
    for p in configuraciones.values():
        validar_parametros(p)

    # Comparación puntual de las cuatro configuraciones originales.
    seleccionados = []
    for presion in P_seleccionadas:
        for factor, p in configuraciones.items():
            r = hallar_equilibrio(p, presion, condiciones_iniciales(p))
            seleccionados.append({'factor_Kf': factor, **r})
            imprimir_equilibrio(r, factor, p)

    # Barrido de la rama de referencia y, opcionalmente, las otras configuraciones.
    resultados = {}
    ramas = {}
    factores = FACTORES_KF if BARRER_TODAS_CONFIGURACIONES else [1.0]
    for factor in factores:
        try:
            rama = calcular_rama(configuraciones[factor])
        except RuntimeError as exc:
            if factor == 1.0:
                raise
            print(f'No se puede continuar la rama Kf/Kf0={factor}: {exc}')
            continue
        resultados[factor] = rama
        resumen_barrido(rama, factor)
        ramas[factor] = extraer_datos(rama)

    graficar_salidas(ramas, p_base)
    if GRAFICAR_ESTADOS:
        graficar_estados(ramas)
    if GRAFICAR_DIAGNOSTICOS:
        graficar_diagnosticos(ramas)
    plt.show()
    return seleccionados, resultados, ramas


if __name__ == '__main__':
    seleccionados, resultados, ramas = main()
