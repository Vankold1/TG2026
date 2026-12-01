# Detección de Anomalías en Tráfico de Redes mediante Modelos de Aprendizaje Automático

Proyecto orientado a la detección de tráfico malicioso en redes mediante modelos de aprendizaje automático, utilizando el dataset **LITNET-2020** y simulando la etapa analítica de un Sistema de Detección de Intrusiones (IDS).

Se comparan tres enfoques con principios de aprendizaje diferentes:
- **Regresión Logística**, como modelo supervisado lineal e interpretable.
- **XGBoost**, como modelo supervisado basado en ensamble de árboles.
- **Isolation Forest**, como enfoque no supervisado basado en aislamiento de anomalías.

El proyecto incluye análisis exploratorio, construcción y preparación de más de 22 millones de flujos de red, tratamiento del desbalance, optimización de hiperparámetros, evaluación binaria y multiclase, análisis por tipo de ataque e interpretabilidad mediante **SHAP**.

---

## Resultados destacados

El mejor desempeño fue obtenido por **XGBoost** sobre el conjunto de prueba:

| Métrica | Resultado |
| --- | ---: |
| Precision | **0.9868** |
| Recall | **0.9999** |
| F1-score | **0.9934** |
| PR-AUC | **0.9999** |
| Macro-Recall | **0.9999** |
| Falsos negativos | **1** |
| Falsos positivos | **2,944** |

De **220,326 registros de ataque** presentes en TEST, solo **uno** fue clasificado como tráfico normal.

En la clasificación multiclase de los siete ataques, XGBoost alcanzó:

**Macro-Precision = 1.0000 · Macro-Recall = 1.0000 · Macro-F1 = 1.0000**

Estos resultados corresponden al dominio experimental de LITNET-2020 y no deben interpretarse como evidencia de generalización automática hacia otras redes.

---

## Objetivo

Comparar el desempeño y la robustez de modelos de aprendizaje automático para la detección de ataques de gusano y DDoS en tráfico de red.

Los objetivos específicos del proyecto incluyen:

- preparar y caracterizar los datos de tráfico de red;
- identificar, seleccionar y transformar variables relevantes;
- evaluar estrategias para el tratamiento del desbalance entre clases;
- implementar modelos supervisados y no supervisados;
- evaluar la cobertura individual de diferentes tipos de ataque;
- comparar los modelos mediante métricas apropiadas para problemas desbalanceados;
- interpretar las decisiones del modelo seleccionado mediante SHAP.

---

## Dataset: LITNET-2020

El proyecto utiliza **LITNET-2020: An Annotated Real-World Network Flow Dataset for Network Intrusion Detection**, construido a partir de tráfico capturado en la infraestructura real de la Lithuanian Research and Education Network (LITNET).

El dataset original contiene **85 características asociadas con los flujos de red** y registros correspondientes a **12 tipos de ataque**.

Repositorio original de LITNET-2020: [Grigaliunas/electronics9050800](https://github.com/Grigaliunas/electronics9050800)

Publicación asociada:

Damaševičius, R., Venckauskas, A., Grigaliūnas, S., Toldinas, J., Morkevičius, N., Aleliūnas, T., & Smuikys, P. (2020). *LITNET-2020: An Annotated Real-World Network Flow Dataset for Network Intrusion Detection*. Electronics, 9(5), 800. https://doi.org/10.3390/electronics9050800

> Los archivos originales de LITNET-2020 no se redistribuyen en este repositorio debido a su tamaño. Para reproducir el proyecto deben obtenerse desde la fuente oficial.
---

## Subconjuntos utilizados

Para delimitar el alcance experimental se seleccionaron seis subconjuntos de LITNET-2020:
| Dataset | Tipo de ataque |
| --- | --- |
| `BLASTER_WORM_v2` | Blaster Worm |
| `REAPER_WORM_v2` | Reaper Worm |
| `RED_WORM_v2` | Code Red Worm |
| `HTTP_FLOOD_v2` | HTTP Flood |
| `ICMP_FLOOD_v2` | ICMP Flood / ICMP-SMF |
| `UDP_FLOOD_v2` | UDP Flood |

Su integración produjo un conjunto de trabajo con:

- **22,576,261 registros**
- **93.49 % tráfico normal**
- **6.51 % tráfico de ataque**
- **7 tipos específicos de ataque**
- dos familias generales: **Flood** y **Worm**

El problema principal se formuló como clasificación binaria:

```text
attack_a = 0  →  tráfico normal
attack_a = 1  →  tráfico de ataque
```
Para los modelos supervisados también se desarrolló una tarea multiclase utilizando `attack_t`, orientada a diferenciar los siete comportamientos maliciosos.

---
## Preparación de los datos

La exploración inicial permitió estudiar la calidad, estructura y utilidad de las características disponibles.
Entre las principales decisiones se encuentran:

- eliminación de **31 variables constantes**;
- exclusión de identificadores utilizados únicamente para trazabilidad;
- exclusión de variables temporales absolutas para reducir riesgo de fuga de información;
- eliminación de atributos construidos específicamente para reconocimiento de ataques;
- revisión de protocolos, puertos, direcciones IP, sistemas autónomos, interfaces, exportadores NetFlow, flags TCP y variables de volumen;
- análisis individual de los diferentes tipos de ataque.

Como resultado se seleccionaron **22 variables predictoras originales**.

---

## Preprocesamiento

El pipeline transforma las 22 variables originales en **49 características** utilizadas para el modelado binario.
Las principales transformaciones son:

### Variables de duración y volumen

Se aplica `log1p` a:

```text
td
ipkt
ibyt
```

para reducir la fuerte asimetría de sus distribuciones.

### Banderas TCP

Se utilizan individualmente:

```text
FIN
SYN
RST
PSH
ACK
URG
ECE
CWR
```

### Variables categóricas de baja cardinalidad

Se aplica **One-Hot Encoding** a:

```text
pr
exp
```

correspondientes al protocolo y al exportador NetFlow.

### Codificación por frecuencia

Se utiliza frecuencia relativa para variables de mayor cardinalidad:

```text
sp
dp
sas
das
stos
in_if
out_if
```

incluyendo puertos, sistemas autónomos, tipo de servicio e interfaces de red.

### Direcciones IP

Las direcciones de origen y destino (`sa`, `da`) reciben una representación compacta basada en:

- frecuencia de la dirección IP exacta;
- frecuencia del prefijo de red;
- indicador IPv6.

Esto permite utilizar información de direccionamiento evitando una expansión dimensional mediante One-Hot Encoding de cada dirección individual.

### Puertos

Además de su frecuencia, los puertos se representan mediante características asociadas con sus rangos funcionales. La configuración utilizada por el pipeline puede consultarse en: [`results/preprocessing/preprocessing_config.json`](results/preprocessing/preprocessing_config.json)

---

## Tratamiento del desbalance

El dataset presenta una distribución global aproximada de:

```text
Tráfico normal   93.49 %
Tráfico de ataque 6.51 %
```

Para los modelos supervisados se analizaron diferentes estrategias sobre TRAIN:

- distribución original;
- ponderación de clases;
- SMOTE;
- ADASYN.
---

# Modelos

## 1. Regresión Logística

La Regresión Logística se utilizó como modelo supervisado lineal de referencia. La mejor configuración global binaria utilizó:

```text
solver          = saga
penalty         = L1
C               = 1.0
SMOTE           = 15 %
threshold       = 0.50
```

Configuración disponible en: [`results/modeling/logistic_regression/binary/final_smote_15pct_tuned/final_config.json`](results/modeling/logistic_regression/binary/final_smote_15pct_tuned/final_config.json)

Aunque el modelo alcanzó un recall global elevado, el análisis desagregado reveló recall igual a cero para HTTP Flood, Blaster Worm y Reaper Worm. El resultado mostró que una única frontera lineal podía representar adecuadamente algunos patrones frecuentes mientras dejaba puntos ciegos para comportamientos minoritarios.

### Cascada de especialistas

Para estudiar este problema se desarrolló una arquitectura en cascada:

```text
                 ┌──────────────────┐
Flujo ─────────► │ Clasificador LR  │
                 │      global      │
                 └────────┬─────────┘
                          │
                    ¿Ataque?
                     /     \
                   Sí       No
                   │        │
                ALERTA      ▼
                       HTTP specialist
                              │
                         Reaper specialist
                              │
                         Blaster specialist
                              │
                              ▼
                       Normal / Ataque
```

Los especialistas se entrenaron mediante esquemas `one-vs-normal` sobre los patrones que el clasificador global no cubría adecuadamente.
La arquitectura incrementó el Macro-Recall:

```text
LR global    0.4551
LR cascada   0.7272
```

A cambio de un aumento de falsas alarmas y una ligera reducción del F1 agregado.

Configuración de la cascada: [`results/modeling/logistic_regression/binary/lr_specialist_cascade/final/final_cascade_config.json`](results/modeling/logistic_regression/binary/lr_specialist_cascade/final/final_cascade_config.json)

---

## 2. XGBoost

XGBoost presentó el mejor desempeño entre los enfoques evaluados. El modelo permitió representar dentro de una única arquitectura diferentes interacciones entre características como:
- protocolos;
- puertos;
- direccionamiento;
- variables de volumen;
- interfaces;
- sistemas autónomos;
- contexto del exportador NetFlow.

XGBoost ya presentó un desempeño elevado bajo la distribución original. Posteriormente se utilizó `scale_pos_weight` para incrementar la sensibilidad frente a la clase ataque.

### Configuración final

```text
n_estimators       = 293
learning_rate      = 0.10
max_depth          = 4
min_child_weight   = 5
gamma              = 0.10
reg_alpha          = 0.10
reg_lambda         = 1.00
subsample          = 1.00
colsample_bytree   = 1.00
scale_pos_weight   = 14.3704
tree_method        = hist
threshold          = 0.50
```

La búsqueda mostró que una configuración relativamente conservadora, con árboles de menor profundidad, divisiones más exigentes y regularización leve, era suficiente para conservar el desempeño.

Configuración reproducible: [`results/modeling/xgboost/binary/xgb_binary_final_config.json`](results/modeling/xgboost/binary/xgb_binary_final_config.json)

---

## 3. Isolation Forest

Isolation Forest se utilizó para analizar el problema desde una perspectiva no supervisada. Se evaluaron dos formulaciones:

**IF-U — Unsupervised**: El modelo se ajusta utilizando todo TRAIN sin proporcionar las etiquetas al estimador.

**IF-N — Normal reference**: El modelo utiliza únicamente tráfico normal de TRAIN como población de referencia.

Ambos escenarios utilizaron:

```text
n_estimators  = 100
max_samples   = 256
max_features  = 1.0
contamination = auto
threshold     = 0.50
```

Configuración disponible en: [`results/modeling/isolation_forest/final_isolation_forest_config.json`](results/modeling/isolation_forest/final_isolation_forest_config.json)

Los resultados mostraron que **tráfico malicioso y anomalía estadística no son necesariamente conceptos equivalentes**. Algunos ataques recurrentes forman patrones suficientemente densos para no ser considerados raros por Isolation Forest, mientras que determinados comportamientos legítimos pueden resultar estadísticamente atípicos.

---

# Comparación final

## Clasificación binaria

| Modelo | Precision | Recall | F1-score | PR-AUC | Macro-Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regresión Logística global | 0.5565 | 0.9276 | 0.6957 | 0.3790 | 0.4551 |
| Regresión Logística + cascada | 0.5288 | 0.9482 | 0.6790 | — | 0.7272 |
| **XGBoost** | **0.9868** | **0.9999** | **0.9934** | **0.9999** | **0.9999** |
| Isolation Forest IF-U | 0.0330 | 0.1068 | 0.0504 | 0.0566 | 0.4588 |
| Isolation Forest IF-N | 0.0419 | 0.1294 | 0.0633 | 0.0588 | 0.4175 |

XGBoost presentó la mejor combinación entre desempeño global, cobertura por tipo de ataque y baja tasa de falsas alarmas.

---

## Clasificación multiclase

Para Regresión Logística y XGBoost se evaluó adicionalmente la identificación del tipo de ataque, utilizando únicamente los registros con `attack_a = 1`.

| Modelo | Macro-Precision | Macro-Recall | Macro-F1 |
| --- | ---: | ---: | ---: |
| Regresión Logística | 0.9898 | 0.9979 | 0.9936 |
| **XGBoost** | **1.0000** | **1.0000** | **1.0000** |

El resultado perfecto de XGBoost debe interpretarse dentro de LITNET-2020. El análisis exploratorio mostró que varias categorías presentan patrones altamente diferenciables mediante puertos, protocolos y variables de direccionamiento.

La configuración multiclase puede consultarse en: [`results/modeling/xgboost/multiclass/xgb_multiclass_params.json`](results/modeling/xgboost/multiclass/xgb_multiclass_params.json)

---

# Interpretabilidad mediante SHAP

El modelo XGBoost seleccionado fue analizado utilizando **SHAP (SHapley Additive exPlanations)**.

Se estudiaron:

- importancia global de las 49 características transformadas;
- importancia agrupada sobre las 22 variables originales;
- dirección de las contribuciones hacia tráfico normal o ataque;
- diferencias de importancia según el tipo de ataque;
- patrones concretos de puertos, protocolos y direccionamiento;
- explicación local del único falso negativo de XGBoost;
- diferencias entre las fronteras de clasificación binaria y multiclase.

Entre las variables con mayor influencia se encontraron:

```text
Direcciones IP de origen y destino
Puertos de origen y destino
Protocolo
Exportador NetFlow
Sistemas autónomos
Interfaces de red
```

El análisis mostró que XGBoost **no utiliza una única regla común para todos los ataques**, sino diferentes combinaciones de variables dependiendo del comportamiento observado. También permitió distinguir entre señales asociadas con el comportamiento técnico de determinados ataques y características más dependientes de la infraestructura particular de LITNET-2020.

---

# Principales hallazgos

El proyecto permitió identificar varios aspectos relevantes:

- El desbalance global no fue la única dificultad del problema.
- Existe heterogeneidad tanto entre los diferentes ataques como dentro del tráfico normal.
- Un recall agregado elevado puede ocultar ataques minoritarios con cobertura deficiente.
- La Regresión Logística mostró las limitaciones de representar comportamientos maliciosos heterogéneos mediante una única frontera lineal.
- Isolation Forest evidenció que tráfico malicioso no equivale necesariamente a rareza estadística.
- XGBoost fue capaz de representar diferentes patrones dentro de un único clasificador.
- La preparación y representación de las variables tuvo un papel determinante en el desempeño.
- Algunas características altamente discriminativas dependen de la infraestructura de LITNET-2020.
- Un desempeño interno elevado no implica automáticamente generalización hacia otras redes.

---

# Estructura del repositorio

La estructura actualmente versionada es:

```text
TG2026/
│
├── notebooks/
│   ├── 01_exploracion_inicial.ipynb
│   ├── 02_unificacion_limpieza.ipynb
│   ├── 03_preprocesamiento_para_modelado.ipynb
│   ├── 04_modelo_regresion_logistica.ipynb
│   ├── 05_modelo_xgboost.ipynb
│   └── 06_modelo_isolation_forest.ipynb
│
├── src/
│   ├── __init__.py
│   └── modeling_utils.py
│
├── results/
│   ├── preprocessing/
│   │   ├── preprocessing_config.json
│   │   └── imbalance_config.json
│   │
│   └── modeling/
│       ├── logistic_regression/
│       │   ├── binary/
│       │   │   ├── final_smote_15pct_tuned/
│       │   │   └── lr_specialist_cascade/
│       │   └── multiclass/
│       │
│       ├── xgboost/
│       │   ├── binary/
│       │   │   ├── hyperparameter_search/
│       │   │   ├── imbalance_experiments/
│       │   │   ├── xgb_binary_final_config.json
│       │   │   └── xgb_binary_tuned_params.json
│       │   └── multiclass/
│       │
│       └── isolation_forest/
│           └── final_isolation_forest_config.json
│
└── .gitignore
```

Además, durante la ejecución se utilizan localmente las carpetas:

```text
data/
├── raw/
├── interim/
├── processed/
└── samples/

models/
```

Estas carpetas no están versionadas.

---

# Notebooks

Los notebooks están organizados según el flujo completo del proyecto.

### 01 — Exploración inicial

[`01_exploracion_inicial.ipynb`](notebooks/01_exploracion_inicial.ipynb)

Inspección inicial de los seis archivos seleccionados:

- estructura;
- dimensiones;
- tipos de datos;
- valores nulos;
- etiquetas;
- distribución inicial de las clases.

### 02 — Unificación y limpieza

[`02_unificacion_limpieza.ipynb`](notebooks/02_unificacion_limpieza.ipynb)

Construcción del dataset unificado mediante procesamiento por chunks y almacenamiento en formato Parquet. Incluye la integración de los seis subconjuntos y la preparación inicial para el análisis exploratorio.

### 03 — Preprocesamiento para modelado

[`03_preprocesamiento_para_modelado.ipynb`](notebooks/03_preprocesamiento_para_modelado.ipynb)

Incluye:

- definición de variables predictoras y objetivos;
- partición TRAIN / VALID / TEST;
- construcción del pipeline;
- transformaciones numéricas y categóricas;
- tratamiento de direcciones IP;
- configuración de estrategias de desbalance.

### 04 — Regresión Logística

[`04_modelo_regresion_logistica.ipynb`](notebooks/04_modelo_regresion_logistica.ipynb)

Incluye:

- baseline;
- comparación de estrategias de desbalance;
- ajuste de hiperparámetros;
- análisis por tipo de ataque;
- diagnósticos `one-vs-normal`;
- cascada de clasificadores especializados;
- evaluación binaria;
- clasificación multiclase.

### 05 — XGBoost

[`05_modelo_xgboost.ipynb`](notebooks/05_modelo_xgboost.ipynb)

Incluye:

- baseline;
- análisis de desbalance;
- `scale_pos_weight`;
- búsqueda de hiperparámetros;
- evaluación sobre TEST;
- análisis de robustez interna;
- clasificación multiclase;
- interpretabilidad SHAP global y local.

### 06 — Isolation Forest

[`06_modelo_isolation_forest.ipynb`](notebooks/06_modelo_isolation_forest.ipynb)

Incluye:

- escenarios IF-U e IF-N;
- análisis del anomaly score;
- evaluación por tipo de ataque;
- diagnósticos de separabilidad;
- análisis de sensibilidad;
- evaluación final sobre TEST.

---

# Código reutilizable

[`src/modeling_utils.py`](src/modeling_utils.py) contiene componentes comunes utilizados durante el modelado, entre ellos:

- pipelines de transformación;
- `FrequencyEncoder`;
- representación de direcciones IP;
- transformaciones `log1p`;
- One-Hot Encoding;
- escalamiento;
- utilidades para estrategias de desbalance;
- funciones comunes de preparación para modelado.

Esto permite mantener consistencia entre los diferentes notebooks y reducir duplicación de código.

---

# Datos y artefactos no versionados

Debido al tamaño del proyecto, los datasets procesados y los modelos entrenados se excluyen deliberadamente mediante `.gitignore`.

Actualmente se ignoran:

```gitignore
data/raw/
data/interim/
data/processed/
data/samples/
models/
*.csv
*.parquet
*.pkl
*.joblib
*.pyc
*.npy
*.png
*.npz
```

Por esta razón, el repositorio está enfocado en:

- código;
- notebooks;
- configuraciones experimentales;
- metodología;
- parámetros finales reproducibles.

Los datos originales deben descargarse desde el repositorio oficial de LITNET-2020.

---

# Cómo reproducir el flujo

## 1. Clonar el repositorio

```bash
git clone https://github.com/Vankold1/TG2026.git
cd TG2026
```

## 2. Descargar LITNET-2020

Obtener los datos desde: https://github.com/Grigaliunas/electronics9050800

Los archivos utilizados por el proyecto son:

```text
BLASTER_WORM_v2.csv
HTTP_FLOOD_v2.csv
ICMP_FLOOD_v2.csv
REAPER_WORM_v2.csv
RED_WORM_v2.csv
UDP_FLOOD_v2.csv
```

y deben ubicarse localmente en:

```text
data/raw/
```

## 3. Ejecutar los notebooks en orden

```text
01_exploracion_inicial.ipynb
          ↓
02_unificacion_limpieza.ipynb
          ↓
03_preprocesamiento_para_modelado.ipynb
          ↓
04_modelo_regresion_logistica.ipynb
05_modelo_xgboost.ipynb
06_modelo_isolation_forest.ipynb
```

Los tres notebooks de modelado utilizan los artefactos generados en las etapas anteriores.

---

# Tecnologías utilizadas

El proyecto fue desarrollado principalmente con:

- **Python**
- **Jupyter Notebook**
- **pandas**
- **NumPy**
- **scikit-learn**
- **XGBoost**
- **imbalanced-learn**
- **SHAP**
- **DuckDB**
- **PyArrow / Parquet**
- **joblib**
- **Matplotlib**

También se implementaron utilidades propias para preprocesamiento y modelado dentro de `src/`.

---

# Autora

**Laura Victoria Beltran Arias**
 
Pontificia Universidad Javeriana  
2026

Trabajo de Grado: **Detección de Anomalías en Tráfico de Redes Mediante Modelos de Aprendizaje Automático**
