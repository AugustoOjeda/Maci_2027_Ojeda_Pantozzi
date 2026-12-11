# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:25:52 2026

Codigo: Modelo dinámico y análisis de estabilidad de la distribución 
volumétrica intracraneal y su interacción con la hemodinámica cerebral

Funcion main 

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

# =====================================
#   Librerias y funciones utilizadas
# =====================================

import numpy as np
from scipy.optimize import root

from Codigos_generales.parametros import (
    parametros,
    condiciones_iniciales
)

from Codigos_generales.modelado_no_lineal import (
    modelo,
    crear_entrada,
    ESTADOS
)

# =====================================
#      Definicion de parametros 
# =====================================

p_iniciales= parametros()

# Autorregulacion deteriorada
p1 = parametros(g=0.5)

# Ausencia de autorregulacion activa
p2 = parametros(g=0)

x0=condiciones_iniciales(p_iniciales)

x1=condiciones_iniciales(p1)

x2=condiciones_iniciales(p2)

entrada_0=crear_entrada(93,93,10)


entrada_1=crear_entrada(93,70,10)


entrada_2=crear_entrada(93,130,10)


# =====================================
#   Busqueda de puntos de equlibrio
# =====================================
sol0 = root(
    lambda x: modelo(0, x, p_iniciales, entrada_0),
    x0
)

sol1 = root(
    lambda x: modelo(11, x, p_iniciales, entrada_1),
    x0
)

sol2 = root(
    lambda x: modelo(14, x, p1, entrada_2),
    x0
)

sol3 = root(
    lambda x: modelo(0, x, p2, entrada_0),
    x1
)

sol4 = root(
    lambda x: modelo(0, x, p_iniciales, entrada_0),
    x2
)


print("Punto de equilibrio con presion estable:", sol0.x)
print("Punto de equilibrio con caida de presion:", sol1.x)
print("Punto de equilibrio con aumento de presion:", sol2.x)
print("Punto de equilibrio analizando un cerebro con autoregulacion deteriorada:", sol3.x)
print("Punto de equilibrio analizando un cerebro con autoregulacion activa:", sol4.x)