# Predicción de Abandono Estudiantil con ML y LLM

Proyecto final de IA – EAFIT. Predice abandono estudiantil usando el dataset *students* de OpenML, un pipeline comparativo de modelos (Baseline, Logistic Regression, Gradient Boosting) y un LLM de Groq para generar explicaciones en español.

2. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```
4. **Abrir el notebook principal**
   ```bash
   jupyter notebook notebooks/main.ipynb
   ```

5. **Video demo**
   > [Enlace al video demo](#)

## Estructura del proyecto

```
proyecto-ia-eafit/
├── .env                  
├── figures/              
├── src/
│   ├── data/
│   │   ├── loader.py     # Carga, target y split
│   │   └── eda.py        # Figuras exploratorias
│   ├── models/
│   │   └── train.py      # Pipelines y comparación de modelos
│   ├── evaluation/
│   │   └── metrics.py    # Figuras de evaluación y SHAP
│   └── llm/
│       └── explainer.py  # Clase ExplainerLLM
└── notebooks/
    └── main.ipynb        # Orquestador principal
```
