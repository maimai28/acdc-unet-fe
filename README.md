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

1. Descarga ACDC de la [página oficial](https://humanheart-project.creatis.insa-lyon.fr/database/). Son 150 pacientes en NIfTI.
2. Para Colab, guarda el archivo en tu Drive como `ACDC.zip`. Para correrlo en tu computadora, descomprímelo en `datos/`.

ACDC tiene licencia CC BY-NC-SA 4.0, así que los datos no se suben a este repositorio. La licencia MIT cubre solo el código.

## Cómo correrlo

En Colab: abre [el notebook](https://colab.research.google.com/github/maimai28/acdc-unet-fe/blob/main/notebooks/entrenar_colab.ipynb),
elige una GPU T4 y ejecuta todas las celdas. Al final copia los resultados a la carpeta `acdc-resultados` de tu Drive.
En tu computadora:

```bash
pip install -r requirements.txt
```

```bash
python -m acdc.entrenar --datos datos --salida results --epocas 60
```

Escribe en `results/`: `splits.json`, `metricas.json`, `bland_altman.png`, `cortes.png` y `unet.pt`.

## Cómo funciona

- **Espaciado.** Cada corte se lleva a píxeles de 1.4 mm para entrenar. La predicción regresa a la malla original y los
  volúmenes se miden con el espaciado del encabezado NIfTI.
- **División.** Se reparte por paciente dentro de cada grupo diagnóstico: 65 % entrenamiento, 15 % validación y 20 % prueba. La
  época se elige con validación; prueba se usa una sola vez.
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
