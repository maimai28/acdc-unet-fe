"""ACDC en miniatura: corazones sintéticos con el mismo formato de carpetas y archivos."""
import nibabel as nib
import numpy as np
import pytest

GRUPOS = ("NOR", "MINF", "DCM", "HCM", "RV")


def corazon(forma, espaciado, radio_vi, rng):
    """VI redondo, miocardio en anillo y VD a un lado, cada uno con su brillo."""
    x, y = np.mgrid[:forma[0], :forma[1]]
    x = (x - forma[0] / 2) * espaciado[0]
    y = (y - forma[1] / 2) * espaciado[1]
    r = np.hypot(x, y)
    plano = np.zeros(forma[:2], np.uint8)
    plano[np.hypot(x - 45, y) < 28] = 1
    plano[r < radio_vi + 10] = 2
    plano[r < radio_vi] = 3
    mascara = np.repeat(plano[..., None], forma[2], axis=2)
    brillo = np.array([60, 200, 90, 220], dtype=np.float32)
    return brillo[mascara] + rng.normal(0, 15, forma).astype(np.float32), mascara


@pytest.fixture(scope="session")
def acdc_sintetico(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("acdc")
    rng = np.random.default_rng(0)
    for i in range(20):
        nombre = f"patient{i + 1:03d}"
        carpeta = raiz / ("training" if i < 15 else "testing") / nombre
        carpeta.mkdir(parents=True)
        (carpeta / "Info.cfg").write_text(f"ED: 1\nES: 12\nGroup: {GRUPOS[i % 5]}\nHeight: 170.0\nNbFrame: 30\nWeight: 70.0\n")
        # tamaños y espaciados distintos por paciente y píxel no siempre cuadrado, como prueba del remuestreo
        espaciado = (float(rng.uniform(1.0, 1.9)), float(rng.uniform(1.0, 1.9)), 10.0)
        forma = (int(rng.integers(180, 260)), int(rng.integers(180, 260)), 4)
        for cuadro, radio in ((1, 26), (12, 17)):
            imagen, mascara = corazon(forma, espaciado, radio, rng)
            for datos, sufijo in ((imagen, ""), (mascara, "_gt")):
                archivo = nib.Nifti1Image(datos, np.diag([*espaciado, 1]))
                nib.save(archivo, carpeta / f"{nombre}_frame{cuadro:02d}{sufijo}.nii.gz")
    return raiz
