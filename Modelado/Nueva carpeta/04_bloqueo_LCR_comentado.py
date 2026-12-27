"""
04 - Prueba de validación: bloqueo de la salida de LCR.
VERSIÓN COMENTADA LÍNEA POR LÍNEA (hace exactamente lo mismo que 04_bloqueo_LCR.py).

Escenarios (el bloqueo se aplica en t = T_BLOQUEO; antes, equilibrio basal):
  A  Control: sin bloqueo.
  B  Bloqueo de la absorción de LCR (Rout -> infinito, Qout = 0) CON cráneo.
  C  El mismo bloqueo SIN cráneo (kE = 0: la PIC no depende del volumen).
  D  (extra) Bloqueo del acueducto (RVEN -> infinito, QVEN = 0) con cráneo.
"""
# =============================================================================
#%% 1) IMPORTS Y CONFIGURACIÓN
# =============================================================================
import numpy as np                      # vectores, matrices y funciones matemáticas
import matplotlib.pyplot as plt         # gráficos
from scipy.integrate import solve_ivp   # integrador de EDO (resuelve x' = f(t, x))

# De nuestro propio código (comun_nl.py, que a su vez importa modelo_hemodinamia.py):
#   PAR        diccionario con TODOS los parámetros del modelo (Tabla 1 + calibrados)
#   x0         estado de equilibrio basal [Va, Vv, W, VVEN, VSAS, Ca]
#   u0         entradas basales [Pao, Pss] = [93, 7.4] mmHg
#   f          la función de estado: devuelve x' = f(t, x, u, p)  (ec. 54 del resumen)
#   algebraicas  calcula todas las presiones y caudales a partir de (x, u, p)
#   volumenes  calcula CBV, VLCR, VBR, Vtot a partir de x (ec. 56: y = C x + c0)
#   VOL_3D     los 3 volúmenes de los ejes del diagrama de fase ('CBV','VLCR','VBR')
#   ETIQ       etiquetas bonitas para los ejes de los gráficos
from comun_nl import PAR, x0, u0, f, algebraicas, volumenes, VOL_3D, ETIQ

T_BLOQUEO = 30.0          # instante en que se "tapona" la salida [min]
T_FINAL = 12 * 60.0       # duración total de la simulación: 12 h expresadas en min
GUARDAR = True            # si es True, guarda las figuras como PNG

# Cada escenario es un diccionario con los PARÁMETROS QUE CAMBIAN al bloquear.
ESCENARIOS = {
    'A  Control (sin bloqueo)':               dict(),                 # no cambia nada
    'B  Bloqueo de absorción, con cráneo':    dict(Rout=1e12),        # Rout enorme -> Qout = (PSAS-Pss)/Rout ≈ 0
    'C  Bloqueo de absorción, sin cráneo':    dict(Rout=1e12, kE=0.0),# además kE = 0 -> PSAS = PSAS0·e^0 = cte
    'D  Bloqueo del acueducto, con cráneo':   dict(RVEN0_s=1e12, alpha_v=0.0),  # RVEN enorme -> QVEN ≈ 0
}
COLORES = ['0.35', '#d1495b', '#2a6fdb', '#edae49']   # gris, rojo, azul, naranja (uno por escenario)


def parametros(t, cambios):
    """Devuelve los parámetros vigentes en el instante t."""
    p = dict(PAR)              # copia de los parámetros basales (para no modificar el original)
    if t >= T_BLOQUEO:         # a partir del bloqueo...
        p.update(cambios)      # ...se reemplazan los parámetros del escenario (Rout, kE, RVEN...)
    return p                   # antes del bloqueo devuelve los basales sin cambios


def rhs(t, x, cambios):
    """Lado derecho de la EDO x' = f(x, u) con los parámetros que corresponden a t."""
    # u0 es constante, por eso se pasa una función que siempre devuelve u0
    return f(t, x, lambda t: u0, parametros(t, cambios))


def colapso_venoso(t, x, cambios):
    """'Evento' para el integrador: vale 0 cuando Vv = 1 mL."""
    return x[1] - 1.0          # x[1] es Vv; el integrador detecta cuándo esto cruza por cero
colapso_venoso.terminal = True # al cruzar por cero, el integrador SE DETIENE
# Motivo: cuando Vv -> 0 la PIC ya alcanzó la presión arterial (paro circulatorio
# cerebral) y el modelo no representa el colapso de las venas.


# =============================================================================
#%% 2) SIMULACIÓN DE CADA ESCENARIO
# =============================================================================
res = {}                                          # acá se guardan los resultados de cada escenario
for nom, cambios in ESCENARIOS.items():           # recorre los 4 escenarios (nombre, parámetros)
    # Se integra en DOS TRAMOS para que el integrador no "salte" por encima del cambio
    # brusco de parámetros en T_BLOQUEO (un salto en medio de un paso lo confundiría).
    # Tramo 1: de 0 a T_BLOQUEO, partiendo del equilibrio x0 (sistema normal).
    s1 = solve_ivp(rhs, (0, T_BLOQUEO), x0, args=(cambios,), method='Radau',
                   rtol=1e-7, atol=1e-9, dense_output=True)
    #   method='Radau'    método implícito, adecuado para sistemas rígidos
    #                     (acá hay constantes de tiempo de 0,3 s a horas)
    #   rtol, atol        tolerancias de error relativo y absoluto
    #   dense_output=True permite evaluar la solución en cualquier t después (s1.sol(t))

    # Tramo 2: de T_BLOQUEO a T_FINAL, partiendo del último estado del tramo 1.
    s2 = solve_ivp(rhs, (T_BLOQUEO, T_FINAL), s1.y[:, -1], args=(cambios,),
                   method='Radau', rtol=1e-7, atol=1e-9, dense_output=True,
                   events=colapso_venoso)     # se corta antes si Vv llega a 1 mL
    t_fin = s2.t[-1]                          # instante real en que terminó (T_FINAL o el colapso)

    # Malla de tiempos para graficar: 60 puntos antes del bloqueo y 1500 después
    t = np.concatenate([np.linspace(0, T_BLOQUEO, 60, endpoint=False),
                        np.linspace(T_BLOQUEO, t_fin, 1500)])
    # Evalúa el estado x(t) en cada tiempo, usando el tramo que corresponde.
    # X queda como matriz 6 x N: cada fila es un estado, cada columna un instante.
    X = np.column_stack([s1.sol(tt) if tt < T_BLOQUEO else s2.sol(tt) for tt in t])
    # Para cada instante, calcula todas las variables algebraicas (presiones, caudales)
    Z = [algebraicas(X[:, k], u0, parametros(t[k], cambios)) for k in range(len(t))]
    g = lambda c: np.array([z[c] for z in Z])   # atajo: extrae la serie temporal de la variable c
    V = volumenes(X, ('CBV', 'VLCR', 'VBR', 'Vtot'))   # 4 salidas de volumen (ec. 56), matriz 4 x N
    # Guarda todo lo que se va a graficar:
    res[nom] = dict(t=t, X=X,
                    PIC=g('PSAS'),            # presión intracraneal = P_SAS
                    PVEN=g('PVEN'),           # presión ventricular
                    PPC=u0[0] - g('PSAS'),    # presión de perfusión cerebral = Pao - PIC
                    CBF=g('Q2'),              # flujo sanguíneo cerebral = Q2
                    Qep=g('Qep'),             # caudal transependimario (ventrículo -> intersticio)
                    CBV=V[0], VLCR=V[1], VBR=V[2], Vtot=V[3],   # salidas de volumen
                    VVEN=X[3], VSAS=X[4], W=X[2],               # estados individuales
                    colapso=s2.status == 1)   # status 1 = el integrador se detuvo por el evento


# =============================================================================
#%% 3) RESUMEN NUMÉRICO EN CONSOLA
# =============================================================================
def primer_t(t, cond):
    """Primer instante en que se cumple la condición (NaN si nunca se cumple)."""
    i = np.where(cond)[0]              # índices donde cond es True
    return t[i[0]] if len(i) else np.nan

for nom, r in res.items():
    t = r['t']
    print(f'\n{nom}')
    # Cuándo terminó y si fue por colapso venoso
    print(f'   fin de la simulación: {t[-1]/60:.2f} h'
          + ('  (colapso venoso: PIC ≈ PAM, flujo cerebral ≈ 0)' if r['colapso'] else ''))
    # Presiones al inicio y al final
    print(f'   PIC: {r["PIC"][0]:.1f} -> {r["PIC"][-1]:.1f} mmHg;  P_VEN: {r["PVEN"][0]:.1f} -> {r["PVEN"][-1]:.1f} mmHg')
    # Momento en que la PIC supera 20 mmHg y en que el CBF cae debajo del 50 % de Qn
    print(f'   PIC > 20 mmHg (umbral clínico) en t = {primer_t(t, r["PIC"] > 20)/60:.2f} h;'
          f'  CBF < 50 % en t = {primer_t(t, r["CBF"] < 0.5*PAR["Qn"])/60:.2f} h')
    # Cada volumen: valor inicial, final y diferencia
    for k in ['CBV', 'VLCR', 'VBR', 'Vtot', 'VVEN', 'VSAS', 'W']:
        print(f'   {k:5s}: {r[k][0]:8.1f} -> {r[k][-1]:8.1f} mL  (Δ = {r[k][-1]-r[k][0]:+7.1f})')


# =============================================================================
#%% 4) FIGURA 1: PRESIONES, FLUJO Y VOLÚMENES VS TIEMPO (grilla 4 x 3)
# =============================================================================
# Lista de (clave en res, etiqueta del eje y) para cada uno de los 12 paneles
paneles = [('PIC', 'PIC = P$_{SAS}$ [mmHg]'), ('PVEN', 'P$_{VEN}$ [mmHg]'),
           ('PPC', 'PPC = P$_{ao}$ − PIC [mmHg]'), ('CBF', 'CBF = Q$_2$ [mL/min]'),
           ('CBV', 'CBV [mL]'), ('VLCR', 'V$_{LCR}$ [mL]'),
           ('VVEN', 'V$_{VEN}$ [mL]'), ('VSAS', 'V$_{SAS}$ [mL]'),
           ('W', 'W (intersticio) [mL]'), ('VBR', 'V$_{BR}$ [mL]'),
           ('Vtot', 'V$_{tot}$ [mL]'), ('Qep', 'Q$_{ep}$ (VEN→intersticio) [mL/min]')]
fig, axs = plt.subplots(4, 3, figsize=(14, 13), sharex=True)   # 12 ejes que comparten eje x
for ax, (k, lab) in zip(axs.flat, paneles):                     # recorre panel por panel
    for (nom, r), c in zip(res.items(), COLORES):               # una curva por escenario
        ax.plot(r['t'] / 60, r[k], color=c, lw=1.7, label=nom)  # tiempo en horas
        if r['colapso']:                                        # si terminó por colapso, marca ✕
            ax.plot(r['t'][-1] / 60, r[k][-1], 'x', color=c, ms=9, mew=2)
    ax.axvline(T_BLOQUEO / 60, color='0.6', ls=':', lw=1)       # línea vertical: inicio del bloqueo
    ax.set_ylabel(lab, fontsize=9); ax.grid(alpha=0.3)
axs[0, 0].axhline(20, color='k', ls='--', lw=0.8)               # umbral clínico de PIC
axs[0, 0].text(0.1, 21, 'umbral clínico 20 mmHg', fontsize=7)
for ax in axs[-1]:
    ax.set_xlabel('t [h]')                                      # etiqueta x solo en la última fila
axs[0, 0].legend(fontsize=7, loc='upper left')
fig.suptitle('Bloqueo de la salida de LCR en t = %.1f h (punteado). '
             '✕: colapso venoso / paro circulatorio cerebral' % (T_BLOQUEO / 60))
fig.tight_layout()                                              # acomoda márgenes
if GUARDAR:
    fig.savefig('bloqueo_LCR_temporal.png', dpi=140)


# =============================================================================
#%% 5) FIGURA 2: CURVA PRESIÓN-VOLUMEN (PIC vs volumen agregado)
# =============================================================================
fig2, ax2 = plt.subplots(figsize=(7, 5))
for (nom, r), c in zip(res.items(), COLORES):
    if nom.startswith('A'):            # el control no agrega volumen: se omite
        continue
    # eje x: cuánto creció el volumen total respecto del inicio; eje y: PIC
    ax2.plot(r['Vtot'] - r['Vtot'][0], r['PIC'], color=c, lw=2, label=nom)
ax2.axhline(u0[0], color='k', ls='--', lw=0.8)    # línea en PIC = Pao: ahí la PPC es cero
ax2.text(1, u0[0] + 2, 'PAM = P$_{ao}$ (la PPC se anula)', fontsize=8)
ax2.set_xlabel('Volumen intracraneal agregado ΔV$_{tot}$ [mL]')
ax2.set_ylabel('PIC = P$_{SAS}$ [mmHg]')
ax2.set_title('Curva presión-volumen durante el bloqueo')
ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
fig2.tight_layout()
if GUARDAR:
    fig2.savefig('bloqueo_LCR_presion_volumen.png', dpi=140)


# =============================================================================
#%% 6) FIGURA 3: TRAYECTORIAS EN EL ESPACIO DE FASE (CBV, VLCR, VBR)
# =============================================================================
fig3 = plt.figure(figsize=(9, 7.5))
ax3 = fig3.add_subplot(111, projection='3d')                # eje 3D
for (nom, r), c in zip(res.items(), COLORES):
    Y = np.array([r[n] for n in VOL_3D])                    # matriz 3 x N con los 3 volúmenes
    ax3.plot(*Y, color=c, lw=2, label=nom)                  # *Y desempaqueta en (x, y, z)
    ax3.scatter(*Y[:, -1], color=c, s=40,                   # punto final: ✕ si colapsó, ● si no
                marker='x' if r['colapso'] else 'o', depthshade=False)
ye = [res['A  Control (sin bloqueo)'][n][0] for n in VOL_3D]   # equilibrio basal (inicio del control)
ax3.scatter(*ye, color='k', s=140, marker='*', depthshade=False, label='equilibrio basal')
ax3.set_xlabel(f'{ETIQ[VOL_3D[0]]} [mL]'); ax3.set_ylabel(f'{ETIQ[VOL_3D[1]]} [mL]')
ax3.set_zlabel(f'{ETIQ[VOL_3D[2]]} [mL]')
ax3.set_title('Bloqueo de LCR en el espacio de fase (%.0f h)' % (T_FINAL / 60))
ax3.legend(fontsize=7, loc='upper left')
ax3.view_init(elev=22, azim=-58)                            # ángulo de cámara inicial
fig3.tight_layout()
if GUARDAR:
    fig3.savefig('bloqueo_LCR_fase_3d.png', dpi=140)
plt.show()                                                  # muestra las figuras en Spyder
