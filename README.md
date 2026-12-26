# ACDC: U-Net 2D + fracción de eyección

[![pruebas](https://github.com/maimai28/acdc-unet-fe/actions/workflows/pruebas.yml/badge.svg)](https://github.com/maimai28/acdc-unet-fe/actions/workflows/pruebas.yml)

Segmenta el ventrículo izquierdo (VI), el miocardio y el ventrículo derecho (VD) en resonancia magnética cardiaca, y mide la
fracción de eyección (FE) a partir de los volúmenes.

## Resultados

Medidos una sola vez en 30 pacientes que la red nunca vio, 6 de cada grupo:

| Medida | Resultado | Meta |
| --- | --- | --- |
| Dice del ventrículo izquierdo | **0.938** | ≥ 0.88 |
| Dice del miocardio | **0.894** | ≥ 0.80 |
| Dice del ventrículo derecho | **0.901** | ≥ 0.80 |
| Error absoluto medio de la FE | **3.2 puntos** | ≤ 7 |

El Dice se calcula en 3D, por paciente y fase, y luego se promedia. La FE predicha casi no tiene sesgo (−0.1 puntos), pero en un
paciente individual la diferencia con la manual va de unos −9 a +9 puntos (límites de acuerdo del 95 %).

![Bland–Altman de la FE en los 30 pacientes de prueba](results/bland_altman.png)

![Tres cortes en diástole de patient003: imagen, segmentación manual y predicha](results/cortes.png)

`patient003` es el primero de la lista de prueba, no uno elegido por verse bien.

### Dónde falla

- **Infarto previo es el grupo más difícil:** error de FE de 5.2 puntos, contra 1.9 en los normales. El peor caso es `patient052`
  (FE manual de 34 %, predicha de 49 %): la red encuentra el VI en la base y lo pierde en los cortes medios y apicales.
- **El VD en sístole** baja a un Dice de 0.87, contra 0.93 en diástole.
- **El recorte de 224 mm** deja fuera el 7 % del corazón de `patient046` en diástole. En los demás pacientes pierde menos del 1 %.

### Límites

- Es una sola división y una sola semilla: no se midió cuánto cambian los números con otra.
- Todos los pacientes son del mismo hospital. Esto no dice cómo funcionaría en otro equipo.
- La red compara contra segmentaciones manuales, que también tienen error.
- No sirve para diagnosticar.

## Lista de entrega

| Casilla | Estado |
| --- | --- |
| Repo público con licencia MIT; README que dice cómo bajar los datos | Listo |
| División por paciente, con semilla fija y estratificada por grupo | Lista: `results/splits.json` |
| Dice en prueba: VI ≥ 0.88, miocardio ≥ 0.80, VD ≥ 0.80 | Cumple |
| Error medio de la FE ≤ 7 puntos y gráfica Bland–Altman | Cumple |
| Pruebas de Dice y volumen en GitHub Actions | Listas; corren con cada cambio |
| Figura de 3 cortes: imagen, manual y predicha | Lista |
| Notebook de Colab de principio a fin en menos de 2 h | Pendiente de correr en Colab. El entrenamiento tardó 1 h 40 min en 4 núcleos de CPU |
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
