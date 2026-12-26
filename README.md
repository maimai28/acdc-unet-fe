# ACDC: U-Net 2D + fracción de eyección

[![pruebas](https://github.com/maimai28/acdc-unet-fe/actions/workflows/pruebas.yml/badge.svg)](https://github.com/maimai28/acdc-unet-fe/actions/workflows/pruebas.yml)

Segmenta el ventrículo izquierdo (VI), el miocardio y el ventrículo derecho (VD) en resonancia magnética cardiaca, y mide la
fracción de eyección (FE) a partir de los volúmenes.

> **Estado: falta entrenar con los datos reales.** El código está completo y probado con corazones sintéticos, pero aquí
> todavía no hay métricas, figuras ni pesos de ACDC.

## Qué falta para terminarlo

| Casilla | Estado |
| --- | --- |
| Repo público con licencia MIT; README que dice cómo bajar los datos | Listo |
| Notebook de Colab de principio a fin en menos de 2 h | Escrito, sin correr en Colab |
| División por paciente, con semilla fija y estratificada por grupo | Lista y probada con datos sintéticos |
| Dice en prueba: VI ≥ 0.88, miocardio ≥ 0.80, VD ≥ 0.80 | Pendiente: necesita los datos |
| Error medio de la FE ≤ 7 puntos y gráfica Bland–Altman | Pendiente: necesita los datos |
| Pruebas de Dice y volumen en GitHub Actions | Listas; corren con cada cambio |
| Figura de 3 cortes: imagen, manual y predicha | Pendiente: la genera el entrenamiento |
| Release `v1.0` con los pesos adjuntos | Pendiente |

## Datos

ACDC son 150 pacientes en NIfTI, 30 por cada uno de cinco grupos. Hay dos formas de obtenerlos:

- **Fuente oficial:** la [página de CREATIS](https://humanheart-project.creatis.insa-lyon.fr/database/). Descomprime el archivo en
  `datos/`.
- **Copia pública:** `python -m acdc.descargar --salida datos` baja 174 MB y comprueba su SHA-256. Las imágenes y las máscaras
  son de [esta copia sin modificar](https://huggingface.co/datasets/YongchengYAO/ACDC). El grupo y los cuadros de diástole y
  sístole salen de las tablas de [esta otra](https://huggingface.co/datasets/mathpluscode/ACDC), porque la primera no trae los
  `Info.cfg`.

Los datos tienen licencia CC BY-NC-SA 4.0 y no se suben a este repositorio. La licencia MIT cubre solo el código. Si usas ACDC,
[sus autores piden citar](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html) a Bernard et al., *IEEE Transactions on
Medical Imaging*, 2018.

## Cómo correrlo

En Colab: abre [el notebook](https://colab.research.google.com/github/maimai28/acdc-unet-fe/blob/main/notebooks/entrenar_colab.ipynb),
elige una GPU T4 y ejecuta todas las celdas. Descarga los datos solo y al final copia los resultados a la carpeta
`acdc-resultados` de tu Drive.
En tu computadora:

```bash
pip install -r requirements.txt
```

```bash
python -m acdc.descargar --salida datos
```

```bash
python -m acdc.entrenar --datos datos --salida results --epocas 40
```

Escribe en `results/`: `splits.json`, `metricas.json`, `bland_altman.png`, `cortes.png` y `unet.pt`.

## Cómo funciona

- **Espaciado.** Cada corte se lleva a píxeles de 1.4 mm para entrenar. La predicción regresa a la malla original y los
  volúmenes se miden con el espaciado del encabezado NIfTI.
- **División.** Se reparte por paciente dentro de cada grupo diagnóstico: 100 para entrenar, 20 para validar y 30 para
  probar. La época se elige con validación; prueba se usa una sola vez.
- **Red.** U-Net 2D con pérdida de entropía cruzada más Dice.
- **FE.** 100 · (volumen en diástole − volumen en sístole) / volumen en diástole.

## Qué transfiere a MYOCARDIA

1. La lectura de NIfTI con su espaciado, el remuestreo a una malla común y el regreso a la malla original.
2. La división por paciente y estratificada, que evita que cortes del mismo corazón caigan en entrenamiento y prueba.
3. La máscara de miocardio como primera etapa: las lesiones de miocarditis están dentro de él.

## Pruebas

```bash
python -m pytest
```

Revisan Dice, volumen y FE en máscaras con respuesta conocida, y todo el camino (leer, entrenar, evaluar) con corazones
sintéticos.

---

Implementación de referencia escrita con Claude Code.
