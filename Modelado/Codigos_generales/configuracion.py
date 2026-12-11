# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:25:52 2026

Codigo: Modelo dinámico y análisis de estabilidad de la distribución 
volumétrica intracraneal y su interacción con la hemodinámica cerebral

Aca se definira la configuracion general del sistema, principalmente todo lo 
relacionado a la simulacion.

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

import numpy as np


def configurar_simulacion(
    t0=0,
    tf=60,
    N=3001,
    metodo="Radau",
    rtol=1e-7,
    atol=1e-9
):

    if tf <= t0:
        raise ValueError(
            "El tiempo final debe superar al inicial."
        )

    if N < 2:
        raise ValueError(
            "Se requieren al menos dos muestras."
        )

    if rtol <= 0 or atol <= 0:
        raise ValueError(
            "Las tolerancias deben ser positivas."
        )

    return {
        "t_span": (t0, tf),
        "t_eval": np.linspace(t0, tf, N),
        "method": metodo,
        "rtol": rtol,
        "atol": atol
    }