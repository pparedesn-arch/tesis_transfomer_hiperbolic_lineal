# Arquitecturas Transformer en Espacios Hiperbólicos y Optimización del Tiempo de Entrenamiento

Implementación experimental y resultados en GPU NVIDIA Tesla T4 para el proyecto de tesis de Licenciatura en Matemática (**Universidad Nacional de San Agustín de Arequipa — UNSA, 2026**).

* **Tesistas:** Patrick Leopoldo Paredes Neira & Reina Eliana Huaquisto Uscamayta
* **Cuaderno principal (Google Colab):** [`experimentos_colab_hypformer_vs_euclidiano.ipynb`](experimentos_colab_hypformer_vs_euclidiano.ipynb)

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pparedesn-arch/tesis_transfomer_hiperbolic_lineal/blob/main/experimentos_colab_hypformer_vs_euclidiano.ipynb)

---

## Estructura del repositorio

```text
├── README.md
├── .gitignore
├── experimentos_colab_hypformer_vs_euclidiano.ipynb
└── resultados_t4/
    ├── exp1_distorsion.csv
    ├── exp2_clasificacion.csv
    ├── exp3_escalabilidad.csv
    ├── reporte_estadistico.json
    ├── tablas_tesis_reales.tex
    ├── fig1_escalabilidad.png
    ├── fig2_clasificacion_vram.png
    ├── fig3_convergencia.png
    └── fig4_disco_poincare_2d.png
```

---

## Modelos comparados ($L = 4$ capas, $H = 4$ cabezas)

1. **`Euc-Standard`** ($\mathbb{R}^d$, Softmax cuadrático $\mathcal{O}(N^2)$, optimizador `Adam`): materializa explícitamente la matriz de atención $QK^\top / \sqrt{d_k} \in \mathbb{R}^{H \times N \times N}$.
2. **`Hyp-Linear`** ($\mathbb{D}_c^d$, Atención Lineal Hiperbólica $\mathcal{O}(N)$, optimizador `RiemannianAdam` vía `geoopt`): proyecta al espacio tangente en el origen $T_{\mathbf{0}}\mathbb{D}_c^d$ mediante $\log_{\mathbf{0}}^c$, aplica el mapa positivo $\phi(x) = \operatorname{elu}(x) + 1$ con contracción asociativa $S_V = \Phi(K)^\top V$ y retorna a $\mathbb{D}_c^d$ mediante $\exp_{\mathbf{0}}^c$. Incluye módulos de *Hyperbolic Neural Networks* (Ganea et al., 2018): `PoincareLinear`, traslaciones de Möbius ($\oplus_c \mathbf{b}$) y regresión logística multinomial hiperbólica (`PoincareMLR`).

---

## Resumen de resultados en GPU Tesla T4 (`QUICK_MODE = True`, semilla `42`)

### 1. Distorsión geodésica en estructuras jerárquicas (`resultados_t4/exp1_distorsion.csv`)

| Dataset | Modelo | $d$ | $c$ | Tiempo/época (s) | VRAM pico (MB) | Distorsión media $\mathcal{D}_{\text{avg}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Cayley(b=3, k=4)` ($N=121$) | `Euc-Standard` | 128 | 0.0 | 0.0155 | 47.9 | 0.1082 |
| `Cayley(b=3, k=4)` ($N=121$) | `Euc-Standard` | 256 | 0.0 | 0.0148 | 90.5 | 0.0707 |
| `Cayley(b=3, k=4)` ($N=121$) | **`Hyp-Linear`** | **8** | 0.1 | 0.0907 | 52.1 | **0.0634** |
| `Cayley(b=3, k=4)` ($N=121$) | **`Hyp-Linear`** | **16** | 0.1 | 0.0857 | 54.8 | **0.0421** |
| `Cayley(b=3, k=5)` ($N=364$) | `Euc-Standard` | 256 | 0.0 | 0.0153 | 127.6 | 0.0994 |
| `Cayley(b=3, k=5)` ($N=364$) | **`Hyp-Linear`** | **16** | 0.1 | 0.0855 | 60.1 | **0.0554** |
| `WordNet-Mammals` ($N=1170$) | `Euc-Standard` | 128 | 0.0 | 0.0179 | 207.0 | 0.2059 |
| `WordNet-Mammals` ($N=1170$) | `Euc-Standard` | 256 | 0.0 | 0.0205 | 263.4 | 0.1083 |
| `WordNet-Mammals` ($N=1170$) | **`Hyp-Linear`** | **8** | 0.1 | 0.0923 | 63.9 | **0.1470** |
| `WordNet-Mammals` ($N=1170$) | **`Hyp-Linear`** | **16** | 0.1 | 0.0862 | **72.6** | **0.0788** |

### 2. Clasificación de nodos en grafos de citación (`resultados_t4/exp2_clasificacion.csv`)

División estratificada `60% / 20% / 20%`.

| Grafo | Modelo | $d$ | Macro-F1 (%) | Micro-F1 (%) | Tiempo/época (s) | VRAM pico (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Cora` ($N=2708$) | `Euc-Standard` | 512 | 88.53 | 89.11 | 0.1423 | 1684.2 |
| `Cora` ($N=2708$) | **`Hyp-Linear`** | **32** | 82.39 | 84.32 | **0.1385** | **299.1** |
| `CiteSeer` ($N=3327$) | `Euc-Standard` | 512 | 72.99 | 76.28 | 0.2166 | 2443.3 |
| `CiteSeer` ($N=3327$) | **`Hyp-Linear`** | **32** | 72.97 | **76.73** | **0.1434** | **399.4** |
| `PubMed` ($N=19717$) | `Euc-Standard` | 512 | `OOM` | `OOM` | `OOM` | `OOM` |
| `PubMed` ($N=19717$) | **`Hyp-Linear`** | **32** | **86.12** | **86.26** | **0.1417** | **759.8** |

### 3. Barrido de escalabilidad $\mathcal{O}(N^2)$ vs. $\mathcal{O}(N)$ (`resultados_t4/exp3_escalabilidad.csv`)

| $N$ | `Euc-Standard` ($d=512$, ms / MB) | `Hyp-Linear` ($d=512$, ms / MB) | `Hyp-Linear` ($d=32$, ms / MB) |
| :---: | :---: | :---: | :---: |
| 500 | 16.91 ms / 201.5 MB | 155.23 ms / 358.1 MB | 89.96 ms / 84.4 MB |
| 1000 | 34.48 ms / 384.2 MB | 120.53 ms / 627.6 MB | 90.62 ms / 102.2 MB |
| 2500 | 134.98 ms / 1404.2 MB | 161.09 ms / 1409.8 MB | **97.33 ms / 157.3 MB** |
| 5000 | 464.17 ms / 4745.9 MB | 303.92 ms / 2710.6 MB | **98.66 ms / 247.6 MB** |
| 10000 | `OOM` | 593.78 ms / 5355.7 MB | **94.04 ms / 433.7 MB** |

---

## Visualizaciones generadas

![Escalabilidad temporal y VRAM](resultados_t4/fig1_escalabilidad.png)

![Clasificación y VRAM en grafos de citación](resultados_t4/fig2_clasificacion_vram.png)

![Curvas de convergencia](resultados_t4/fig3_convergencia.png)

![Comparativa 2D en disco de Poincaré](resultados_t4/fig4_disco_poincare_2d.png)

---

## Reproducibilidad en Google Colab

1. Abre [`experimentos_colab_hypformer_vs_euclidiano.ipynb`](experimentos_colab_hypformer_vs_euclidiano.ipynb) en Google Colab y selecciona **`GPU T4`** (`Entorno de ejecución -> Cambiar tipo de entorno de ejecución`).
2. Para replicar esta corrida de validación rápida, mantén `QUICK_MODE = True` en la celda de configuración.
3. Para el protocolo completo de 5 semillas (`[42, 123, 456, 789, 2026]`), pruebas estadísticas pareadas (`Shapiro-Wilk`, prueba $t$ pareada, `Wilcoxon`, IC 95% en `reporte_estadistico.json`) y árboles de Cayley hasta $k = 7$, cambia a `QUICK_MODE = False`.
