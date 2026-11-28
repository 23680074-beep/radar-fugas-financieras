# Radar de Fugas Financieras y Consumo Cotidiano

Proyecto final de Análisis y Exploración de Datos (**INC-2505**) desarrollado con **DuckDB**, **Python**, **SciPy**, **Scikit-Learn**, **Plotly** y **Streamlit**.

## 1. Situación, Datos y Ética (U1)
* **Pregunta de decisión:** ¿Qué horarios, días de la semana y hábitos impulsivos concentran las mayores fugas de efectivo y cuánto ahorro se logra al recortar un porcentaje del consumo impulsivo?
* **Dataset y justificación:** Bitácora propia (`data/bitacora_consumo.csv`) procesada en DuckDB (`data/fugas_financieras.duckdb`). Incluye variables numéricas (`monto_mxn`, `hora_decimal`), categóricas (`categoria`, `dia_semana`, `metodo_pago`) y binarias (`es_impulsivo`, `es_fin_semana`).
* **Protocolo ético:** Registros anonimizados sin números de cuenta, tarjetas, referencias bancarias ni datos personales de terceros.

## 2. Metodología Analítica (U2 – U5)
* **Descriptiva y Tukey (U2):** Media, mediana, desviación estándar, rango, histograma, boxplot y anomalías con $Q_3 + 1.5 \times \text{IQR}$, comparando fin de semana frente a días hábiles.
* **Limpieza (U3):** Imputación por mediana por categoría, *capping* con límite de Tukey y estandarización Z-score, mostrando tabla comparativa antes y después.
* **Inferencia (U4):** Prueba *t* de Welch con IC del 95 % y regresión lineal simple con correlación de Pearson, verificando supuestos y recordando que correlación no implica causalidad.
* **Segmentación K-Means (U5):** Elección de $k$ mediante coeficiente de silueta, nombres propios de perfiles y una acción distinta por cada perfil.

## 3. Ejecución Local
```bash
pip install -r requirements.txt
python src/motor_analisis.py
streamlit run app.py