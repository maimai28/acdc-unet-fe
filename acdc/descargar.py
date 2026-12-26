"""Descarga una copia pública de ACDC y la deja con las carpetas de la versión oficial.

Uso: python -m acdc.descargar --salida RUTA

Las imágenes y máscaras vienen de una copia sin modificar en Hugging Face. Esa copia no trae los `Info.cfg`, así que el
grupo y los cuadros de diástole y sístole se toman de las tablas de otra copia. La fuente oficial es
https://humanheart-project.creatis.insa-lyon.fr/database/ y la licencia de los datos es CC BY-NC-SA 4.0.
"""
import argparse
import csv
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

IMAGENES = "https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/8280a85865b1f96a2fc345bbf615ba45890c11ea/"
TABLAS = "https://huggingface.co/datasets/mathpluscode/ACDC/resolve/4a312b610f395eda5dc0aa36f087dd6ca9991e41/"
ARCHIVOS = {     # dirección: SHA-256 esperado
    IMAGENES + "Images.zip": "35bf8cccb74acbd83a2d335894640c2eb2c66f83bc731d0b5839d9342d070cbf",
    IMAGENES + "Masks.zip": "11086fd4c2baa6f32a3b1caedef43f8cd6b66e096b37d83742252c95f3eb7722",
    TABLAS + "train.csv": "fe249f8fb9806e5455f3bda6847a0872523cc8a976684fc4c007943da27e5466",
    TABLAS + "test.csv": "390669d3e8359346141ba463b5b4c8e2fc8043f9ae7462843a15a15d6809faf4",
}


def bajar(url, sha256):
    with urllib.request.urlopen(url, timeout=120) as respuesta:
        contenido = respuesta.read()
    if hashlib.sha256(contenido).hexdigest() != sha256:
        raise ValueError(f"{url}: el archivo no es el esperado (SHA-256 distinto)")
    return contenido


def ordenar(imagenes, mascaras, tablas, salida):
    """Escribe training|testing/patientXXX/ con sus dos volúmenes, sus máscaras y su Info.cfg. Regresa cuántos pacientes."""
    imagenes, mascaras = (zipfile.ZipFile(io.BytesIO(z)) for z in (imagenes, mascaras))
    n = 0
    for conjunto, tabla in tablas.items():
        for fila in csv.DictReader(io.StringIO(tabla.decode())):
            carpeta = Path(salida) / conjunto / fila["pid"]
            carpeta.mkdir(parents=True, exist_ok=True)
            ed, es = int(fila["ed_frame"]), int(fila["es_frame"])
            for cuadro in (ed, es):
                base = f"{fila['pid']}_frame{cuadro:02d}"
                (carpeta / f"{base}.nii.gz").write_bytes(imagenes.read(f"Images/{base}.nii.gz"))
                (carpeta / f"{base}_gt.nii.gz").write_bytes(mascaras.read(f"Masks/{base}_gt.nii.gz"))
            (carpeta / "Info.cfg").write_text(f"ED: {ed}\nES: {es}\nGroup: {fila['pathology']}\n")
            n += 1
    return n


def main():
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--salida", type=Path, default=Path("datos"))
    args = args.parse_args()
    imagenes, mascaras, entrenamiento, prueba = (bajar(*par) for par in ARCHIVOS.items())
    n = ordenar(imagenes, mascaras, {"training": entrenamiento, "testing": prueba}, args.salida)
    if n != 150:
        raise ValueError(f"se esperaban 150 pacientes y hay {n}")
    print(f"{n} pacientes en {args.salida}")


if __name__ == "__main__":
    main()
