"""Lectura de ACDC, división por paciente y preparación de cortes 2D."""
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

PIXEL_MM = 1.4       # todos los cortes se llevan a este tamaño de píxel
LADO = 160           # recorte central, en píxeles: 224 mm


@dataclass
class Fase:
    """Un volumen 3D (diástole o sístole) con su segmentación manual."""
    imagen: np.ndarray        # (x, y, corte)
    mascara: np.ndarray
    espaciado: tuple          # mm por eje, del encabezado NIfTI


def leer_info(carpeta):
    """Info.cfg de ACDC: cuadros ED y ES, y grupo diagnóstico."""
    pares = (linea.split(":", 1) for linea in (carpeta / "Info.cfg").read_text().splitlines() if ":" in linea)
    info = {k.strip(): v.strip() for k, v in pares}
    return {"ED": int(info["ED"]), "ES": int(info["ES"]), "grupo": info["Group"]}


def buscar_pacientes(raiz):
    """{id: carpeta} de todos los pacientes, estén o no en subcarpetas training/ y testing/."""
    return {p.parent.name: p.parent for p in sorted(Path(raiz).rglob("Info.cfg"))}


def leer_fase(carpeta, fase):
    base = f"{carpeta.name}_frame{leer_info(carpeta)[fase]:02d}"
    imagen = nib.load(carpeta / f"{base}.nii.gz")
    mascara = nib.load(carpeta / f"{base}_gt.nii.gz")
    if imagen.shape != mascara.shape:
        raise ValueError(f"{base}: imagen {imagen.shape} y máscara {mascara.shape} no coinciden")
    return Fase(imagen.get_fdata(dtype=np.float32), np.asarray(mascara.dataobj).astype(np.uint8),
                tuple(float(z) for z in imagen.header.get_zooms()[:3]))


def dividir(pacientes, semilla=2026, fraccion_val=0.15, fraccion_prueba=0.2):
    """Divide por PACIENTE y estratifica por grupo: sus cortes nunca caen en dos conjuntos."""
    por_grupo = defaultdict(list)
    for paciente, carpeta in pacientes.items():
        por_grupo[leer_info(carpeta)["grupo"]].append(paciente)
    rng = random.Random(semilla)
    division = {"entrenamiento": [], "validacion": [], "prueba": []}
    for grupo in sorted(por_grupo):
        ids = sorted(por_grupo[grupo])
        rng.shuffle(ids)
        n_prueba, n_val = round(len(ids) * fraccion_prueba), round(len(ids) * fraccion_val)
        division["prueba"] += ids[:n_prueba]
        division["validacion"] += ids[n_prueba:n_prueba + n_val]
        division["entrenamiento"] += ids[n_prueba + n_val:]
    return {k: sorted(v) for k, v in division.items()}


def guardar_division(division, ruta):
    Path(ruta).write_text(json.dumps(division, indent=1) + "\n")


def normalizar(volumen):
    """Recorta a los percentiles 1 y 99 y deja media 0 y desviación 1: la IRM no tiene unidades fijas."""
    bajo, alto = np.percentile(volumen, (1, 99))
    v = np.clip(volumen, bajo, alto)
    return (v - v.mean()) / (v.std() + 1e-6)


def _ventana(origen, destino):
    """Rebanadas que centran un eje de largo `origen` en otro de largo `destino` (recorta o rellena)."""
    n = min(origen, destino)
    a, b = (origen - n) // 2, (destino - n) // 2
    return slice(a, a + n), slice(b, b + n)


def a_malla_comun(volumen, espaciado, orden):
    """Remuestrea el plano a PIXEL_MM y recorta al centro. Regresa (corte, LADO, LADO)."""
    v = zoom(volumen, (espaciado[0] / PIXEL_MM, espaciado[1] / PIXEL_MM, 1), order=orden)
    salida = np.zeros((LADO, LADO, v.shape[2]), dtype=v.dtype)
    (ox, dx), (oy, dy) = _ventana(v.shape[0], LADO), _ventana(v.shape[1], LADO)
    salida[dx, dy] = v[ox, oy]
    return salida.transpose(2, 0, 1)


def a_malla_original(probabilidades, forma, espaciado):
    """Inversa de `a_malla_comun` para la salida de la red: (corte, clase, LADO, LADO) -> etiquetas.

    Se interpolan las probabilidades y el máximo se toma al final, en la resolución original: así los
    volúmenes se miden con el espaciado del encabezado.
    """
    nx, ny = (round(forma[i] * espaciado[i] / PIXEL_MM) for i in (0, 1))
    completa = np.zeros((*probabilidades.shape[:2], nx, ny), dtype=np.float32)
    completa[:, 0] = 1                                   # fuera del recorte: fondo
    (dx, ox), (dy, oy) = _ventana(nx, LADO), _ventana(ny, LADO)
    completa[:, :, dx, dy] = probabilidades[:, :, ox, oy]
    fina = zoom(completa, (1, 1, forma[0] / nx, forma[1] / ny), order=1)
    return fina.argmax(axis=1).transpose(1, 2, 0).astype(np.uint8)
