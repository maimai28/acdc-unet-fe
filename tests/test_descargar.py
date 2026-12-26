"""El descargador debe dejar las mismas carpetas que la versión oficial, sin usar la red."""
import io
import zipfile

import numpy as np
import pytest

from acdc import datos, descargar


def test_ordenar_reconstruye_las_carpetas_oficiales(acdc_sintetico, tmp_path):
    originales = datos.buscar_pacientes(acdc_sintetico)
    zips = {"Images": io.BytesIO(), "Masks": io.BytesIO()}
    tablas = {"training": "pid,pathology,ed_frame,es_frame\n", "testing": "pid,pathology,ed_frame,es_frame\n"}
    for nombre, carpeta in originales.items():
        info = datos.leer_info(carpeta)
        tablas[carpeta.parent.name] += f"{nombre},{info['grupo']},{info['ED']},{info['ES']}\n"
    for nombre, zip_ in zips.items():
        with zipfile.ZipFile(zip_, "w") as z:
            for archivo in acdc_sintetico.rglob("*.nii.gz"):
                if archivo.name.endswith("_gt.nii.gz") == (nombre == "Masks"):
                    z.write(archivo, f"{nombre}/{archivo.name}")
    n = descargar.ordenar(zips["Images"].getvalue(), zips["Masks"].getvalue(),
                          {k: v.encode() for k, v in tablas.items()}, tmp_path)
    copia = datos.buscar_pacientes(tmp_path)
    assert n == len(copia) == len(originales)
    for nombre, carpeta in originales.items():
        assert copia[nombre].parent.name == carpeta.parent.name
        assert datos.leer_info(copia[nombre]) == datos.leer_info(carpeta)
        for fase in ("ED", "ES"):
            a, b = datos.leer_fase(carpeta, fase), datos.leer_fase(copia[nombre], fase)
            assert np.array_equal(a.imagen, b.imagen) and np.array_equal(a.mascara, b.mascara)


def test_bajar_rechaza_un_archivo_distinto(tmp_path):
    (tmp_path / "x").write_bytes(b"otra cosa")
    with pytest.raises(ValueError, match="SHA-256"):
        descargar.bajar((tmp_path / "x").as_uri(), "0" * 64)
