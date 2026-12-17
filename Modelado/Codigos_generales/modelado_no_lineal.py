# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:25:52 2026

Codigo: Modelo dinámico y análisis de estabilidad de la distribución 
volumétrica intracraneal y su interacción con la hemodinámica cerebral

En este codigo se podra encontrar el modelo no lineal utilizado para el 
analisis

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

# ================================
#     Librerias utilizadas
# ================================

import numpy as np

# ==============================================
# Indentificacion de estados salidas y entradas
# ==============================================

ESTADOS = [
    "Va", "Vv", "W",
    "Vven", "Vsas", "Ca"
]

SALIDAS = [
    "CBV", "VLCR", "VBR", "Vtot",
    "CBF", "PIC", "PPC", "Ca"
]

ENTRADAS = [
    "Pao", "Pss"
]

PA_POR_MMHG = 133.322387415

# ================================
#      Definicion del modelo
# ================================

def radio(V):

    return np.cbrt(
        (3 * V * 1e-6) / (4 * np.pi)
    )

def geometria(x, p):

    Va, Vv, W, Vven, Vsas, Ca = x

    VBR = (
        p["Vcel"]
        + p["Vc0"]
        + Va
        + Vv
        + W
        + Vven
    )

    Vtot = VBR + Vsas

    delta_Vbr = VBR - p["VBR0"]

    delta_Vtot = (
        delta_Vbr
        + Vsas
        - p["Vsas0"]
    )

    Ri = radio(Vven)
    Re = radio(VBR)

    phi = W / (W + p["Vcel"])

    return {
        "VBR": VBR,
        "Vtot": Vtot,
        "delta_Vbr": delta_Vbr,
        "delta_Vtot": delta_Vtot,
        "Ri": Ri,
        "Re": Re,
        "phi": phi
    }

def mecanica_parenquima(geo, Psas, p):

    # Radios basales
    a = p["a"]
    b = p["b"]

    # Parametros mecanicos
    G = p["G"]
    M = p["M"]

    # Desplazamientos de las fronteras
    ui = geo["Ri"] - a
    ue = geo["Re"] - b

    # Deformacion volumetrica media
    E = (
        3 * (b**2 * ue - a**2 * ui)
        / (b**3 - a**3)
    )

    # Presion intersticial media
    pbar = p["pbar0"] + (
        Psas - p["Psas0"]
        + M * E
        - 4 * G * ue / b
    ) / p["alpha"]

    # Tension total media
    Sbar = (
        Psas
        + (4 * G / 3) * E
        - 4 * G * ue / b
    )

    # Tension radial periventricular
    Si = Psas + 4 * G * (
        ui / a - ue / b
    )

    return {
        "ui": ui,
        "ue": ue,
        "E": E,
        "pbar": pbar,
        "Sbar": Sbar,
        "Si": Si
    }

def transporte_intersticial(W, geo, pbar, Pven, Psas, p):

    # Radios de referencia
    a = p["a"]
    b = p["b"]

    # Constantes geometricas
    m1 = 3 * (b**2 - a**2) / (2 * (b**3 - a**3))

    m2 = 3 * (b**5 - a**5) / (5 * (b**3 - a**3))

    # Conductividad del parenquima
    kh = p["k0"] * W / p["W0"]

    # Conductancias de las interfaces
    Gep = p["Gep0"] * (geo["Ri"] / a)**2

    Gpi = p["Gpi0"] * (geo["Re"] / b)**2

    # Coeficientes de la matriz
    M11 = 4 * np.pi * kh + Gep * (1/a - m1)

    M12 = -8 * np.pi * kh * a**3 + Gep * (a**2 - m2)

    M21 = 4 * np.pi * kh - Gpi * (1/b - m1)

    M22 = -8 * np.pi * kh * b**3 - Gpi * (b**2 - m2)

    # Construccion del sistema matricial
    M = np.array([
        [M11, M12],
        [M21, M22]
    ])

    B = np.array([
        Gep * (Pven - pbar),
        Gpi * (pbar - Psas)
    ])

    # Resolucion del sistema lineal
    d, c = np.linalg.solve(M, B)

    # Presiones intersticiales en las fronteras
    pint = pbar + d * (1/a - m1) + c * (a**2 - m2)

    pext = pbar + d * (1/b - m1) + c * (b**2 - m2)

    # Caudales
    Qep = Gep * (Pven - pint)

    Qbf = Gpi * (pext - Psas)

    return {
        "d": d,
        "c": c,
        "m1": m1,
        "m2": m2,
        "pint": pint,
        "pext": pext,
        "Qep": Qep,
        "Qbf": Qbf,
        "kh": kh,
        "Gep": Gep,
        "Gpi": Gpi
    }

def variables_algebraicas(t, x, p, u):

    Va, Vv, W, Vven, Vsas, Ca = x

    Pao, Pss = u(t)

    geo = geometria(x, p)

    Psas = p["Psas0"] * np.exp(
        p["kE"] * geo["delta_Vtot"]
    )

    mec = mecanica_parenquima(geo, Psas, p)

    pbar = mec["pbar"]
    Sbar = mec["Sbar"]
    Si = mec["Si"]

    delta_Vbr = geo["delta_Vbr"]
    delta_Vtot = geo["delta_Vtot"]

    # 4. Presión arterial
    Pa = Sbar + Va / Ca

    # 5. Presión venosa
    Pv = (
    Sbar
    + p["Pv0"]
    - p["Psas0"]
    + (Vv - p["Vv0"]) / p["Cv"]
    )
    
    # 6. Presión ventricular

    Ri = geo["Ri"]

    Aven = 4 * np.pi * Ri**2

    T = (
        p["Gamma"]
        + p["kstretch"] * (Aven / p["Ae"] - 1)
        )

    Pven = Si + 2 * T / (Ri * PA_POR_MMHG)

    # 7. Resistencia precapilar
    Rpre = p["Rpre0"] * (p["Va0"] / Va)**2

    # 8. Resistencia ventricular
    Rpre = p["Rpre0"] * (p["Va0"] / Va)**2
    
    Rven = (
    250 + 10 * np.exp(0.048 * Sbar)
    ) / 60
    
    # 9. Presión capilar
    Pc = (
       Pa / Rpre
       + Pv / p["Rpost"]
       + p["Kf"] * (pbar + p["Omega"])
       - p["If"]
       ) / (
       1 / Rpre
       + 1 / p["Rpost"]
       + p["Kf"]
         )

    # 10. Caudales vasculares
    Q1 = (Pao - Pa) / p["Ra"]

    Q2 = (Pa - Pc) / Rpre

    Q3 = (Pc - Pv) / p["Rpost"]

    Q4 = max(Pv - max(Sbar, Pss), 0) / p["Rb"]

    # 11. Filtración capilar
    Jf = p["Kf"] * (Pc - pbar - p["Omega"])

    # 12. Circulación de líquidos intracraneales


    hid = transporte_intersticial(
      W, geo, pbar, Pven, Psas, p
     )

    Qbf = hid["Qbf"]

    Qep = hid["Qep"]

    Qven = (Pven - Psas) / Rven

    Qout = max(Psas - Pss, 0) / p["Rout"]


    # 13. Autorregulación cerebral
    e = (Q2 - p["Qn"]) / p["Qn"]

    A = p["Ad"] if e < 0 else p["Ac"]

    Ca_obj = p["Can"] * (
        1 - A * np.tanh(p["g"] * e / A)
    )

    # 14. Salidas del modelo (sección 1.4 del informe)
    CBV = Va + Vv + p["Vc0"]
    VLCR = Vven + Vsas
    VBR = geo["VBR"]
    Vtot = geo["Vtot"]
    CBF = Q2
    PIC = Psas
    PPC = Pao - PIC

    # Se conserva la clave anterior para compatibilidad.
    V = CBV

    return {
        "CBV": CBV,
        "VLCR": VLCR,
        "VBR": VBR,
        "Vtot": Vtot,
        "CBF": CBF,
        "PIC": PIC,
        "PPC": PPC,
        "Ca": Ca,
        "Pa": Pa,
        "Pc": Pc,
        "Pv": Pv,
        "pbar": pbar,
        "Sbar": Sbar,
        "Si": Si,
        "T": T,
        "Ri": geo["Ri"],
        "Re": geo["Re"],
        "phi": geo["phi"],
        "E": mec["E"],
        "Psas": Psas,
        "Pven": Pven,
        "Q1": Q1,
        "Q2": Q2,
        "Q3": Q3,
        "Q4": Q4,
        "Jf": Jf,
        "Qbf": Qbf,
        "Qven": Qven,
        "Qout": Qout,
        "Rpre": Rpre,
        "Rven": Rven,
        "Ca_obj": Ca_obj,
        "e": e,
        "V": V,
        "Qep": Qep,
        "pint": hid["pint"],
        "pext": hid["pext"],
        "kh": hid["kh"],
        "Gep": hid["Gep"],
        "Gpi": hid["Gpi"],
        "d": hid["d"],
        "c": hid["c"],
        "delta_Vtot": delta_Vtot,
        "Pao": Pao,
        "Pss": Pss,
        "delta_Vbr": delta_Vbr,
         }

def modelo(t, x, p, u):

    z = variables_algebraicas(t, x, p, u)

    Ca = x[5]

    dVa_dt = z["Q1"] - z["Q2"]

    dVv_dt = z["Q3"] - z["Q4"]

    dW_dt = z["Jf"] + z["Qep"] - z["Qbf"]

    dVven_dt = p["If"] - z["Qven"] - z["Qep"]

    dVsas_dt = (
        z["Qven"]
        + z["Qbf"]
        - z["Qout"]
    )

    dCa_dt = (z["Ca_obj"] - Ca) / p["tau"]

    return np.array([
        dVa_dt,
        dVv_dt,
        dW_dt,
        dVven_dt,
        dVsas_dt,
        dCa_dt
    ])

def salidas(t, x, p, u):

    z = variables_algebraicas(t, x, p, u)

    return np.array([z[nombre] for nombre in SALIDAS])

def crear_entrada(Pao0, Paof, tcambio, Pss0=7.4, Pssf=None):

    if Pssf is None:
        Pssf = Pss0

    def entrada(t):

        if t < tcambio:
            Pao = Pao0
            Pss = Pss0
        else:
            Pao = Paof
            Pss = Pssf

        return Pao, Pss

    return entrada


def verificar_balances(t, x, p, u):

    z = variables_algebraicas(t, x, p, u)
    dx = modelo(t, x, p, u)

    error_capilar = (
        z["Q2"]
        - z["Q3"]
        - z["Jf"]
        - p["If"]
    )

    error_global = (
        np.sum(dx[:5])
        - (z["Q1"] - z["Q4"] - z["Qout"])
    )

    return {
        "error_capilar": error_capilar,
        "error_global": error_global
    }