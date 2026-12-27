"""
03 - Soluciones temporales de los 3 volúmenes (CBV, V_LCR, V_BR).

Figura 1: todas las trayectorias del diagrama de fase, eje de tiempo
          logarítmico (el sistema tiene escalas de 0.3 s a ~5 h).
Figura 2: un caso representativo (bolo de LCR) en tiempo lineal, con Vtot y
          la PIC (P_SAS) como referencia, separando la respuesta rápida (0-30 min)
          de la lenta (0-33 h).

Spyder: ejecutar por celdas (Ctrl+Enter) o el archivo entero (F5).
"""
#%% Imports y configuración
import numpy as np
import matplotlib.pyplot as plt
from comun_nl import (x0, u0, VOL_3D, ETIQ, volumenes, condicion_inicial,
                      condiciones_iniciales, simular, equilibrio, jacobianos,
                      algebraicas)

T_FINAL = 2000.0                       # min
D_CBV, D_LCR, D_W = 4.0, 15.0, 10.0    # mismas perturbaciones que en 02
GUARDAR = True

xe, _, _ = equilibrio(x0, u0)
ye = volumenes(xe)
A, _ = jacobianos(xe, u0)
taus = np.sort(-1 / np.linalg.eigvals(A).real)

#%% Integración de todas las condiciones iniciales
tray = []
for nom, fam, a, b, c in condiciones_iniciales(D_CBV, D_LCR, D_W):
    t, X = simular(condicion_inicial(a, b, c, xe), T_FINAL)
    tray.append((nom, fam, t, X, volumenes(X)))

#%% Figura 1: los 3 volúmenes vs tiempo (escala log)
cmap = plt.get_cmap('viridis')
ncubo = sum(1 for tr in tray if tr[1] == 'cubo')
fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for k, (nom, fam, t, X, Y) in enumerate(tray):
    if fam == 'cubo':
        col, ls = cmap(k / (ncubo - 1)), '-'
    else:
        col, ls = '0.45', '--'
    for i, ax in enumerate(axs):
        ax.plot(t[1:], Y[i, 1:], color=col, ls=ls, lw=1.2,
                label=nom if i == 0 else None)
for i, ax in enumerate(axs):
    ax.axhline(ye[i], color='crimson', lw=1, ls=':')
    for tau in taus:
        ax.axvline(tau, color='0.8', lw=0.8, zorder=0)
    ax.set_ylabel(f'{ETIQ[VOL_3D[i]]} [mL]')
    ax.set_xscale('log'); ax.grid(alpha=0.3, which='both')
axs[-1].set_xlabel('t [min] (escala log; líneas grises verticales: constantes de tiempo τ_i)')
axs[0].legend(fontsize=7, ncol=4, loc='upper right')
axs[0].set_title('Soluciones temporales de los volúmenes (punteado rojo: equilibrio)')
fig.tight_layout()
if GUARDAR:
    fig.savefig('soluciones_temporales.png', dpi=150)

#%% Figura 2: caso representativo en tiempo lineal (bolo de LCR +30 mL)
xi = condicion_inicial(0.0, 2 * D_LCR, 0.0, xe)
t, X = simular(xi, T_FINAL)
Y = volumenes(X, ('CBV', 'VLCR', 'VBR', 'Vtot'))
PIC = np.array([algebraicas(X[:, k], u0)['PSAS'] for k in range(X.shape[1])])

fig2, axs2 = plt.subplots(5, 2, figsize=(12, 11), sharex='col')
for col, tmax, unidad, esc in [(0, 30.0, 'min', 1.0), (1, T_FINAL, 'h', 60.0)]:
    m = t <= tmax
    series = [(Y[0], 'CBV [mL]'), (Y[1], 'V$_{LCR}$ [mL]'), (Y[2], 'V$_{BR}$ [mL]'),
              (Y[3], 'V$_{tot}$ [mL]'), (PIC, 'PIC = P$_{SAS}$ [mmHg]')]
    for r, (s, lab) in enumerate(series):
        ax = axs2[r, col]
        ax.plot(t[m] / esc, s[m], color='#2a6fdb', lw=1.6)
        ax.axhline(s[-1], color='crimson', ls=':', lw=1)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel(lab, fontsize=9)
    axs2[-1, col].set_xlabel(f't [{unidad}]')
axs2[0, 0].set_title('Respuesta rápida (0-30 min)')
axs2[0, 1].set_title('Respuesta lenta (hasta %.0f h)' % (T_FINAL / 60))
fig2.suptitle('Bolo de LCR de +%.0f mL en t = 0 (repartido entre VEN y SAS)' % (2 * D_LCR))
fig2.tight_layout()
if GUARDAR:
    fig2.savefig('caso_bolo_LCR.png', dpi=150)
plt.show()

#%% Resumen numérico del caso representativo
def t_cruce(s, frac=0.05):
    """Primer tiempo a partir del cual |s - s*| < frac * |s(0) - s*| para siempre."""
    err = np.abs(s - s[-1]); lim = frac * max(err[0], err.max())
    fuera = np.where(err > lim)[0]
    return t[fuera[-1] + 1] if len(fuera) else 0.0

for nom, s in zip(['CBV', 'VLCR', 'VBR', 'Vtot'], Y):
    print(f'{nom:5s}: y(0) = {s[0]:8.2f}  extremo = {s[np.argmax(np.abs(s - s[-1]))]:8.2f}'
          f'  y(T) = {s[-1]:8.2f}   t_5% = {t_cruce(s):8.2f} min')
print(f'PIC  : inicial {PIC[0]:.2f} mmHg -> final {PIC[-1]:.2f} mmHg')
