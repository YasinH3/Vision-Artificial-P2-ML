# Lectura automática de paneles de carretera

Sistema de visión artificial que localiza los paneles azules en imágenes de carretera y lee su texto. Usa técnicas clásicas (MSER, umbralización adaptativa, RANSAC y clasificadores de scikit-learn), sin redes neuronales.

Práctica 2 de la asignatura Visión Artificial (URJC, curso 2025-2026).

![Panel detectado y leído en una imagen de carretera](docs/images/deteccion.jpg)

## Cómo funciona

1. **Detección del panel.** MSER propone regiones, que se puntúan comparando su máscara de color azul con la de un panel ideal. Después se eliminan las repetidas y las contenidas en otras.
2. **Localización de caracteres.** Dentro del panel se aplica un umbral adaptativo, se extraen los contornos y se filtran por color, tamaño y altura.
3. **Agrupación en líneas.** RANSAC ajusta rectas casi horizontales a los centros de los caracteres.
4. **Reconocimiento.** Cada carácter se clasifica con PCA + SVM entre 62 clases (`0-9`, `a-z`, `A-Z`).

El resultado une las líneas con `+`. En este panel es `A6+AStorga49+Madrid376`, con un único error (`S` por `s`):

<img src="docs/images/panel_leido.png" alt="Caracteres localizados y reconocidos en el panel" width="420">

## Resultados

**Clasificación de caracteres** (15 500 imágenes de test):

| Clasificador | Accuracy | Macro F1 |
|---|---|---|
| LDA + Bayes Gaussiano | 0,9288 | 0,9290 |
| LDA + KNN (k=5) | 0,9577 | 0,9578 |
| **PCA + SVM (RBF)** | **0,9708** | **0,9708** |

**Lectura de paneles recortados** (74 paneles), según la distancia de Levenshtein `d` entre el texto leído y el real:

| Métrica | Valor |
|---|---|
| Paneles con d < 5 | 34 / 74 |
| Paneles con d < 10 | 55 / 74 |
| Distancia media | 6,5 |

**Detección de paneles** (102 imágenes de test), medida con *average precision* (AP):

| Detector | AP (IoU > 0,5) | AP (IoU > 0,7) |
|---|---|---|
| Este proyecto | 66,4 % | 65,9 % |
| Referencia del profesorado | 68,7 % | 60,9 % |

## Instalación

Requiere Python 3.13 o superior.

```bash
git clone https://github.com/YasinH3/Vision-Artificial-P2-ML.git
cd Vision-Artificial-P2-ML
python -m venv .venv
source .venv/bin/activate      # En Windows: .venv\Scripts\activate
pip install -e .
```

La opción `-e` es necesaria: los scripts buscan `data/` y `results/` dentro del repositorio.

## Datos

Las imágenes son material de la asignatura y **no se incluyen en el repositorio**. Para ejecutar los scripts hay que colocarlas en `data/` con esta estructura:

```
data/
├── detection/
│   ├── train/              Imágenes de carretera y gt.txt
│   ├── test/               Imágenes de carretera y gt.txt
│   └── resultado_jmbuena_road_panels.txt    Detecciones de referencia
├── ocr/
│   ├── train/              Una carpeta por carácter: 0-9, may/A-Z y min/a-z
│   └── test/               Misma organización que train/
└── ocr_panels/             Paneles recortados y gt.txt
```

## Uso

| Ejercicio | Comando | Qué hace |
|---|---|---|
| 1 y 2 | `python scripts/evaluar_clasificadores.py --classifier pca_svm` | Entrena y evalúa un clasificador (`lda_bayes`, `knn` o `pca_svm`) |
| 2 | `python scripts/comparar_clasificadores.py` | Compara los tres y guarda las gráficas |
| 3 | `python scripts/leer_paneles.py` | Lee los paneles ya recortados |
| 3 | `python scripts/evaluar_paneles.py` | Calcula las distancias de Levenshtein |
| 4 | `python scripts/leer_carretera.py` | Detecta y lee paneles en imágenes de carretera |
| 4 | `python scripts/evaluar_deteccion.py` | Dibuja las curvas precisión-recall del detector |

`leer_paneles.py` y `leer_carretera.py` aceptan `--visualize_ocr` para ver el resultado imagen a imagen (cualquier tecla avanza y ESC termina la visualización). También admiten otras imágenes con `--test_path` y otra carpeta de salida con `--output_dir`. Todos los scripts muestran sus opciones con `--help`.

`scripts/analizar_paneles.py` obtiene estadísticas de los paneles. El desarrollo paso a paso está en `notebooks/pipeline_explorer.ipynb`; para abrirlo, instala antes `pip install -e ".[notebook]"`.

### Formato de salida

Cada línea de `resultado.txt` describe un panel:

```
fichero;x1;y1;x2;y2;clase;score;texto
```

## Estructura

```
├── src/panel_ocr/          Código reutilizable
│   ├── classifiers/        Clasificadores de caracteres
│   ├── detectors.py        Detectores de paneles (MSER)
│   ├── panel_reader.py     Lectura de un panel recortado
│   ├── data.py             Carga de imágenes y anotaciones
│   └── paths.py            Rutas por defecto
├── scripts/                Programas ejecutables
├── notebooks/              Desarrollo paso a paso del lector
├── data/                   Imágenes (no incluidas, ver «Datos»)
├── results/                Ficheros de resultados y gráficas
└── docs/memoria.pdf        Memoria de la práctica
```

Las imágenes anotadas se guardan en `results/*/imgs/` y no se versionan, porque los scripts las regeneran.

## Limitaciones

- Los caracteres sobre fondo rojo o naranja, como algunos números de carretera, se pierden en el filtro de color.
- Se confunden caracteres muy parecidos en la tipografía de los paneles, como `0`/`O` o `1`/`I`/`l`.
- En paneles de baja resolución los contornos se fragmentan y la lectura empeora.

La [memoria](docs/memoria.pdf) explica las decisiones de diseño. Se escribió antes de reorganizar el repositorio, así que las rutas y los nombres de archivo que cita son los antiguos.

## Autores

Yasin Hanin Boukaddidi, Pablo Andrés González Vega y Rafael Mata Rivas.

Los datos, la clase base de los clasificadores y parte de los scripts de evaluación proceden del material de la asignatura, de José M. Buenaposada (URJC).
