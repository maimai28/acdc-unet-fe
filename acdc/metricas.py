"""Dice, volúmenes y fracción de eyección."""
import numpy as np

# Etiquetas de ACDC
VD, MIOCARDIO, VI = 1, 2, 3
ESTRUCTURAS = {"VD": VD, "miocardio": MIOCARDIO, "VI": VI}


def dice(pred, real, etiqueta):
    """2|A∩B| / (|A|+|B|) sobre el volumen completo. Si la estructura no está en ninguno, vale 1."""
    a, b = pred == etiqueta, real == etiqueta
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def volumen_ml(mascara, etiqueta, espaciado_mm):
    """Vóxeles por volumen de vóxel. El espaciado sale del encabezado NIfTI; 1 mL = 1000 mm³."""
    return float((mascara == etiqueta).sum() * np.prod(espaciado_mm) / 1000)


def fraccion_eyeccion(edv, esv):
    """FE en %, a partir de los volúmenes al final de la diástole y de la sístole."""
    if edv <= 0:
        raise ValueError("El volumen diastólico debe ser positivo")
    return 100 * (edv - esv) / edv
