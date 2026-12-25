"""Los errores que arruinan un pipeline de IRM sin avisar: división, espaciado y orientación."""
import numpy as np
import pytest
import torch

from acdc import datos, entrenar, metricas
from acdc.modelo import UNet, perdida


def test_ningun_paciente_esta_en_dos_conjuntos(acdc_sintetico):
    pacientes = datos.buscar_pacientes(acdc_sintetico)
    division = datos.dividir(pacientes, fraccion_val=0.25, fraccion_prueba=0.25)
    todos = [i for ids in division.values() for i in ids]
    assert len(todos) == len(set(todos)) == len(pacientes) == 20
    for ids in division.values():                # los cinco grupos están en los tres conjuntos
        assert {datos.leer_info(pacientes[i])["grupo"] for i in ids} == {"NOR", "MINF", "DCM", "HCM", "RV"}
    assert division == datos.dividir(pacientes, fraccion_val=0.25, fraccion_prueba=0.25)


def test_ir_y_volver_de_la_malla_comun_conserva_mascara_y_fe(acdc_sintetico):
    """Con una red perfecta, el pipeline debe regresar casi la misma máscara y la misma FE."""
    for carpeta in datos.buscar_pacientes(acdc_sintetico).values():
        volumenes = []
        for fase in ("ED", "ES"):
            f = datos.leer_fase(carpeta, fase)
            comun = datos.a_malla_comun(f.mascara, f.espaciado, orden=0)
            perfecta = np.eye(4, dtype=np.float32)[comun].transpose(0, 3, 1, 2)
            vuelta = datos.a_malla_original(perfecta, f.mascara.shape, f.espaciado)
            assert vuelta.shape == f.mascara.shape
            for etiqueta in metricas.ESTRUCTURAS.values():
                assert metricas.dice(vuelta, f.mascara, etiqueta) > 0.95
            volumenes.append([metricas.volumen_ml(m, metricas.VI, f.espaciado) for m in (f.mascara, vuelta)])
        (edv, edv2), (esv, esv2) = volumenes
        assert metricas.fraccion_eyeccion(edv2, esv2) == pytest.approx(metricas.fraccion_eyeccion(edv, esv), abs=2)
        assert metricas.fraccion_eyeccion(edv, esv) == pytest.approx(100 * (1 - (17 / 26) ** 2), abs=2)


def test_aumento_mueve_imagen_y_mascara_juntas():
    x = np.zeros((4, 64, 64), np.float32)
    x[:, 20:40, 28:50] = 1
    y = (x > 0).astype(np.int64)
    x2, y2 = entrenar.aumentar(x.copy(), y.copy(), np.random.default_rng(0))
    for a, b, original in zip(x2, y2, y):
        umbral = (a.max() + a.min()) / 2
        assert metricas.dice((a > umbral).astype(int), b, 1) > 0.95
        assert (b != original).any()


def test_la_red_aprende_un_lote(acdc_sintetico):
    torch.manual_seed(0)
    pacientes = datos.buscar_pacientes(acdc_sintetico)
    x, y = entrenar.cortes(pacientes, list(pacientes)[:1])
    x, y = torch.from_numpy(x[:4, ::2, ::2])[:, None], torch.from_numpy(y[:4, ::2, ::2])
    red = UNet(base=8)
    opt = torch.optim.Adam(red.parameters(), lr=1e-2)
    for _ in range(120):
        opt.zero_grad()
        valor = perdida(red(x), y)
        valor.backward()
        opt.step()
    pred = red(x).argmax(1).numpy()
    assert all(metricas.dice(pred, y.numpy(), e) > 0.9 for e in metricas.ESTRUCTURAS.values())


def test_corrida_completa_escribe_todos_los_resultados(acdc_sintetico, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["entrenar", "--datos", str(acdc_sintetico), "--salida", str(tmp_path), "--epocas", "1"])
    entrenar.main()
    for nombre in ("splits.json", "metricas.json", "unet.pt", "bland_altman.png", "cortes.png"):
        assert (tmp_path / nombre).stat().st_size > 0
