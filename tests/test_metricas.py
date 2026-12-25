"""Máscaras sintéticas con respuesta conocida."""
import numpy as np
import pytest

from acdc import metricas


def test_dice_a_mano():
    a, b = np.zeros((4, 4, 1), int), np.zeros((4, 4, 1), int)
    a[:2, :2] = 3                     # 4 vóxeles
    b[:2, 1:3] = 3                    # 4 vóxeles, 2 en común
    assert metricas.dice(a, b, metricas.VI) == pytest.approx(0.5)
    assert metricas.dice(a, a, metricas.VI) == 1
    assert metricas.dice(a, b, metricas.VD) == 1      # ausente en las dos
    assert metricas.dice(a, np.zeros_like(a), metricas.VI) == 0


def test_volumen_de_un_cilindro_con_voxel_anisotropico():
    espaciado, radio, cortes = (1.25, 1.25, 10.0), 30.0, 6
    x, y = (np.mgrid[:80, :80] - 39.5) * 1.25
    disco = np.where(np.hypot(x, y) <= radio, metricas.VI, 0)
    mascara = np.repeat(disco[..., None], cortes, axis=2)
    esperado = np.pi * radio**2 * cortes * 10 / 1000          # mm³ -> mL
    assert metricas.volumen_ml(mascara, metricas.VI, espaciado) == pytest.approx(esperado, rel=0.01)


def test_fraccion_de_eyeccion():
    assert metricas.fraccion_eyeccion(120, 48) == pytest.approx(60)
    with pytest.raises(ValueError):
        metricas.fraccion_eyeccion(0, 0)
