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
    "Pa", "Pc", "Pv", "Pbr",
    "Psas", "Pven", "Q2", "V"
]

ENTRADAS = [
    "Pao", "Pss"
]

# ================================
#      Definicion del modelo
# ================================


def variables_algebraicas(t, x, p, u):

    # Variables de estado
    Va, Vv, W, Vven, Vsas, Ca = x

    # Entradas externas
    Pao, Pss = u(t)

    # 1. Variaciones volumétricas
    delta_Vbr = (
        (Va - p["Va0"])
        + (Vv - p["Vv0"])
        + (W - p["W0"])
        + (Vven - p["Vven0"])
    )

    delta_Vtot = delta_Vbr + (Vsas - p["Vsas0"])

    # 2. Presión subaracnoidea
    Psas = p["Psas0"] * np.exp(
        p["kE"] * delta_Vtot
    )

    # 3. Presión del parénquima
    Pbr = (
        Psas
        + p["delta_Pbr0"]
        + delta_Vbr / p["Cbr"]
    )

    # 4. Presión arterial
    Pa = Pbr + Va / Ca

    # 5. Presión venosa
    Pv = (
        Pbr
        + p["delta_Pv0"]
        + (Vv - p["Vv0"]) / p["Cv"]
    )

    # 6. Presión ventricular
    Pven = (
        Pbr
        + p["av"] * Vven**3
        + p["bv"] * Vven**2
        + p["cv"] * Vven
        + p["dv"]
    )

    # 7. Resistencia precapilar
    Rpre = p["Rpre0"] * (p["Va0"] / Va)**2

    # 8. Resistencia ventricular
    Rven = (
        p["Rven0"]
        + p["alpha_v"] * np.exp(p["beta_v"] * Pbr)
    )

    # 9. Presión capilar
    Pc = (
        Pa / Rpre
        + Pv / p["Rpost"]
        + p["Kf"] * (Pbr + p["Omega"])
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

    Q4 = max(Pv - max(Pbr, Pss), 0) / p["Rb"]

    # 11. Filtración capilar
    Jf = p["Kf"] * (Pc - Pbr - p["Omega"])

    # 12. Circulación de líquidos intracraneales
    Qbf = (Pbr - Psas) / p["Rbf"]

    Qven = (Pven - Psas) / Rven

    Qout = max(Psas - Pss, 0) / p["Rout"]

    # 13. Autorregulación cerebral
    e = (Q2 - p["Qn"]) / p["Qn"]

    A = p["Ad"] if e < 0 else p["Ac"]

    Ca_obj = p["Can"] * (
        1 - A * np.tanh(p["g"] * e / A)
    )

    # 14. Volumen vascular total
    V = Va + Vv + p["Vc0"]

    return {
        "Pa": Pa,
        "Pc": Pc,
        "Pv": Pv,
        "Pbr": Pbr,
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

    dW_dt = z["Jf"] - z["Qbf"]

    dVven_dt = p["If"] - z["Qven"]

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