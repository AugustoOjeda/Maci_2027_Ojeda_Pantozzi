"""
02 - Diagrama de fase 3D en el espacio de los volúmenes (CBV, V_LCR, V_BR).

Se integran trayectorias desde condiciones iniciales perturbadas alrededor del
equilibrio basal (vértices de un cubo y puntos sobre los ejes) y se proyectan
sobre los 3 volúmenes. Se marcan el equilibrio y las direcciones de los dos
modos lentos (autovectores del jacobiano proyectados).

Nota: el sistema tiene 6 estados; el diagrama es la proyección R^6 -> R^3.
Ca arranca en su valor de equilibrio en todas las trayectorias.

Spyder: para rotar el gráfico 3D con el mouse, usar backend interactivo
(Herramientas > Preferencias > Consola IPython > Gráficos > Backend: Automático)
o escribir  %matplotlib qt  en la consola antes de ejecutar.
"""
#%% Imports y configuración
import numpy as np
import matplotlib.pyplot as plt
from comun_nl import (PAR, x0, u0, VOL_3D, ETIQ, volumenes, C_vol,
                      condicion_inicial, condiciones_iniciales, simular, equilibrio, jacobianos)

T_FINAL = 2000.0          # min (≈ 7 veces la constante de tiempo más lenta)
# Amplitud de las perturbaciones iniciales [mL] de sangre, LCR y líquido
# intersticial (dVBR = dCBV + dVVEN + dW). Con +-(4, 15, 10) mL la PIC inicial
# va de ~3 a ~40 mmHg.
D_CBV, D_LCR, D_W = 4.0, 15.0, 10.0
GUARDAR = True

#%% Equilibrio y modos lentos
xe, _, _ = equilibrio(x0, u0)
ye = volumenes(xe)
A, _ = jacobianos(xe, u0)
ev, V = np.linalg.eig(A)
idx = np.argsort(-ev.real)
ev, V = ev.real[idx], V.real[:, idx]
C = C_vol()[0]

#%% Condiciones iniciales
cis = condiciones_iniciales(D_CBV, D_LCR, D_W)

#%% Integración
trayectorias = []
for nom, fam, a, b, c in cis:
    xi = condicion_inicial(a, b, c, xe)
    t, X = simular(xi, T_FINAL)
    Y = volumenes(X)
    trayectorias.append((nom, fam, t, X, Y))
    print(f'{nom:18s} -> y(T) - y* = {np.round(Y[:, -1] - ye, 5)} mL')

#%% Figura 3D
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
cmap = plt.get_cmap('viridis')
for i, (nom, fam, t, X, Y) in enumerate(trayectorias):
    col = cmap(i / (len(trayectorias) - 1)) if fam == 'cubo' else '0.45'
    ax.plot(Y[0], Y[1], Y[2], color=col, lw=1.4, alpha=0.9)
    ax.scatter(*Y[:, 0], color=col, s=22, marker='o', depthshade=False)
ax.scatter(*ye, color='crimson', s=140, marker='*', depthshade=False,
           label='equilibrio x*', zorder=10)
# direcciones de los modos lentos (proyectadas)
for j, (col, lab) in enumerate([('crimson', f'modo lento λ1 (τ={-1/ev[0]:.0f} min)'),
                                ('darkorange', f'modo λ2 (τ={-1/ev[1]:.1f} min)')]):
    d = C @ V[:, j]; d = d / np.linalg.norm(d) * 25
    ax.plot(*np.c_[ye - d, ye + d], color=col, ls='--', lw=1.6, label=lab)
ax.set_xlabel(f'{ETIQ[VOL_3D[0]]} [mL]'); ax.set_ylabel(f'{ETIQ[VOL_3D[1]]} [mL]')
ax.set_zlabel(f'{ETIQ[VOL_3D[2]]} [mL]')
ax.set_title('Diagrama de fase (proyección en ' + ', '.join(ETIQ[n] for n in VOL_3D) + ')\n'
             'puntos: condiciones iniciales; color: vértices del cubo; gris: ejes')
ax.legend(loc='upper left', fontsize=8)
ax.view_init(elev=22, azim=-58)
fig.tight_layout()
if GUARDAR:
    fig.savefig('diagrama_fase_3d.png', dpi=150)

#%% Proyecciones 2D (planos de fase)
pares = [(0, 1), (0, 2), (1, 2)]
fig2, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for ax2, (i, j) in zip(axs, pares):
    for k, (nom, fam, t, X, Y) in enumerate(trayectorias):
        col = cmap(k / (len(trayectorias) - 1)) if fam == 'cubo' else '0.45'
        ax2.plot(Y[i], Y[j], color=col, lw=1.2)
        ax2.plot(Y[i, 0], Y[j, 0], 'o', color=col, ms=4)
    for jm, colm in [(0, 'crimson'), (1, 'darkorange')]:
        d = C @ V[:, jm]; d2 = d[[i, j]]
        if np.linalg.norm(d2) > 0.3 * np.linalg.norm(d):   # solo si el modo se ve en este plano
            d2 = d2 / np.linalg.norm(d2) * 25
            ax2.plot([ye[i] - d2[0], ye[i] + d2[0]], [ye[j] - d2[1], ye[j] + d2[1]],
                     '--', color=colm, lw=1.2)
    ax2.plot(ye[i], ye[j], '*', color='crimson', ms=14)
    ax2.set_xlabel(f'{ETIQ[VOL_3D[i]]} [mL]'); ax2.set_ylabel(f'{ETIQ[VOL_3D[j]]} [mL]')
    ax2.grid(alpha=0.3)
fig2.suptitle('Planos de fase (proyecciones 2D). Rojo: modo lento λ1; naranja: modo λ2')
fig2.tight_layout()
if GUARDAR:
    fig2.savefig('planos_fase_2d.png', dpi=150)
plt.show()
