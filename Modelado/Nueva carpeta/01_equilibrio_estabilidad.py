"""
01 - Equilibrio y estabilidad local del modelo de hemodinamia cerebral.

  1) Búsqueda del/los punto(s) de equilibrio f(x*, u0) = 0 con fsolve desde
     muchas semillas aleatorias (para ver si el equilibrio es único).
  2) Jacobiano A = df/dx en x* (diferencias centrales) y sus autovalores.
  3) Constantes de tiempo y proyección de cada modo sobre las salidas de
     volumen (CBV, VLCR, VBR, Vtot y W): qué volumen "mueve" cada autovalor.

Pensado para Spyder: ejecutar por celdas (Ctrl+Enter) o el archivo entero (F5).
Requiere: numpy, scipy, y en la misma carpeta modelo_hemodinamia.py y comun_nl.py
"""
#%% Imports
import numpy as np
from comun_nl import (PAR, x0, u0, f, jacobianos, ESTADOS, volumenes, C_vol,
                      equilibrio)

SALIDAS_V = ['CBV', 'VLCR', 'VBR', 'Vtot', 'W']   # ec. (57) + W como referencia

np.set_printoptions(precision=4, linewidth=160, suppress=False)

#%% 1) Equilibrio basal
xe, res, ok = equilibrio(x0, u0)
print('Equilibrio basal (u = [Pao, Pss] = %s mmHg)' % u0)
for n, v in zip(ESTADOS, xe):
    print(f'   {n:5s} = {v:12.6f}')
print(f'   |f(x*)|_max = {res:.2e}   convergió = {ok}')
ye = volumenes(xe, SALIDAS_V)
print('Volúmenes en el equilibrio:',
      ', '.join(f'{n} = {v:.3f} mL' for n, v in zip(SALIDAS_V, ye)))

#%% 2) ¿Es único? Búsqueda multi-semilla
rng = np.random.default_rng(0)
N_SEMILLAS = 300
raices = []
for k in range(N_SEMILLAS):
    s = x0 * np.concatenate([rng.uniform(0.6, 1.4, 5), rng.uniform(0.3, 3.0, 1)])
    try:
        with np.errstate(all='ignore'):
            xk, rk, okk = equilibrio(s, u0)
    except Exception:
        continue
    if okk and rk < 1e-8 and np.all(xk[:5] > 0) and xk[5] > 0:
        if not any(np.allclose(xk, r, rtol=1e-6) for r in raices):
            raices.append(xk)
print(f'\nSemillas: {N_SEMILLAS}  ->  equilibrios físicos distintos encontrados: {len(raices)}')
for r in raices:
    print('   ', r)

#%% 3) Jacobiano y autovalores
A, B = jacobianos(xe, u0)
ev, V = np.linalg.eig(A)
orden = np.argsort(-ev.real)          # del más lento al más rápido
ev, V = ev[orden], V[:, orden]
print('\nJacobiano A = df/dx en x*  [1/min]:')
print(A)
print('\nAutovalores (del más lento al más rápido):')
C = C_vol(SALIDAS_V)[0]
for i, lam in enumerate(ev):
    tau = -1 / lam.real
    v = np.real(V[:, i])
    v = v / np.abs(v).max()
    yv = C @ v                     # proyección sobre (CBV, VLCR, VBR, Vtot, W)
    print(f'  λ{i+1} = {lam.real:12.5e} {lam.imag:+.1e}j   τ = {tau:10.4g} min'
          f'   ({tau*60:9.3g} s)   estado dominante: {ESTADOS[np.argmax(np.abs(v))]:5s}'
          f'   proy. (CBV,VLCR,VBR,Vtot,W) = {np.round(yv, 3)}')

estable = np.all(ev.real < 0)
print('\nTodos los autovalores tienen parte real negativa:', estable)
print('Todos reales (sin oscilaciones locales):', np.all(np.abs(ev.imag) < 1e-9))
print('Rigidez (|λmax| / |λmin|) = %.3g' % (np.abs(ev.real).max() / np.abs(ev.real).min()))

#%% 4) Robustez del jacobiano numérico frente al paso de diferenciación
for rel in [1e-4, 1e-5, 1e-6, 1e-7]:
    Ar, _ = jacobianos(xe, u0, rel=rel)
    print(f'paso relativo {rel:.0e}:  autovalores = {np.sort(np.linalg.eigvals(Ar).real)}')

#%% 5) Matriz de entrada y ganancias estáticas sobre los 3 volúmenes
# dy*/du = -C A^{-1} B  (cuánto cambia cada volumen de equilibrio por mmHg de entrada)
G0 = -C @ np.linalg.solve(A, B)
print('\nGanancia estática de los volúmenes [mL/mmHg]:')
print('            Pao        Pss')
for n, g in zip(SALIDAS_V, G0):
    print(f'  {n:6s} {g[0]:10.4f} {g[1]:10.4f}')

np.savez('equilibrio_basal.npz', xe=xe, A=A, B=B, autovalores=ev, autovectores=V)
print('\nGuardado: equilibrio_basal.npz')
