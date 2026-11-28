import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

from src.motor_analisis import ejecutar_flujo

st.set_page_config(
    page_title="Radar de Fugas Financieras · INC-2505",
    layout="wide",
)


@st.cache_data
def obtener_resultados():
    return ejecutar_flujo()


datos = obtener_resultados()
df_base = datos["df"].copy()
comparativa_u3 = datos["comparativa_u3"].copy()
tukey_info = datos["tukey"]
sil_info = datos["silueta"]
inf_global = datos["inferencia"]

# --- Barra lateral interactiva ---
st.sidebar.header("Filtros y Simulador de Ahorro")

cats_sel = st.sidebar.multiselect(
    "Categorías",
    options=sorted(df_base["categoria"].unique()),
    default=sorted(df_base["categoria"].unique()),
)

perfiles_sel = st.sidebar.multiselect(
    "Perfiles de gasto (K-Means)",
    options=sorted(df_base["perfil_gasto"].unique()),
    default=sorted(df_base["perfil_gasto"].unique()),
)

recorte_pct = st.sidebar.slider(
    "Simulador: % de recorte en consumo impulsivo",
    min_value=0,
    max_value=80,
    value=30,
    step=5,
)

df = df_base[
    df_base["categoria"].isin(cats_sel) & df_base["perfil_gasto"].isin(perfiles_sel)
].copy()

if df.empty:
    st.warning("Selecciona al menos una categoría y un perfil en la barra lateral.")
    st.stop()

# --- Encabezado y Storytelling (U6) ---
st.title("Radar de Fugas Financieras y Consumo Cotidiano")
st.subheader(
    f"Hallazgo principal: El gasto promedio en fin de semana es ${inf_global['media_finde']:.2f} MXN "
    f"frente a ${inf_global['media_semana']:.2f} MXN entre semana "
    f"(IC 95% diferencia: [${inf_global['ic_inf']:.2f}, ${inf_global['ic_sup']:.2f}], "
    f"p = {inf_global['p_val_t']:.4f})."
)

gasto_total = df["monto_limpio"].sum()
gasto_impulsivo = df.loc[df["es_impulsivo"] == 1, "monto_limpio"].sum()
ahorro_est = gasto_impulsivo * (recorte_pct / 100.0)
total_anomalias = int(df["anomalia_tukey"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gasto Total Limpio (MXN)", f"${gasto_total:,.2f}")
c2.metric("Consumo Impulsivo (MXN)", f"${gasto_impulsivo:,.2f}")
c3.metric(f"Ahorro Proyectado ({recorte_pct}%)", f"${ahorro_est:,.2f} MXN")
c4.metric("Anomalías Tukey", f"{total_anomalias} registros")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Contexto, Ética y Decisión (U1/U6)",
    "2. Exploración y Limpieza (U2/U3)",
    "3. Inferencia Estadística (U4)",
    "4. Perfiles K-Means y Acciones (U5)",
])

# --- PESTAÑA 1 ---
with tab1:
    st.markdown("### Situación, pregunta de decisión y protocolo ético (U1)")
    st.write(
        "- **Pregunta de decisión:** ¿Qué horarios, días de la semana y hábitos impulsivos concentran "
        "las mayores fugas de efectivo y cuánto ahorro se obtiene al recortar un porcentaje del consumo impulsivo?"
    )
    st.write(
        "- **Justificación del dataset:** Bitácora propia de movimientos cotidianos (`bitacora_consumo.csv`) "
        "almacenada y consultada en **DuckDB** (`consumo_auditado`). Combina variables numéricas (`monto_mxn`, "
        "`hora_decimal`), categóricas (`categoria`, `dia_semana`, `metodo_pago`) y binarias (`es_impulsivo`, "
        "`es_fin_semana`) diseñadas para evaluar diferencias entre periodos, tendencias horarias y perfiles de gasto."
    )
    st.write(
        "- **Protocolo ético y privacidad:** Todos los registros fueron anonimizados antes de su análisis; "
        "no contienen números de cuenta, tarjetas, referencias bancarias, nombres de terceros ni ubicaciones exactas."
    )

    st.markdown("### Recomendación sustentada en los análisis (U6)")
    st.success(
        f"Al recortar un **{recorte_pct}%** el consumo impulsivo del filtro actual "
        f"(${gasto_impulsivo:,.2f} MXN), se recuperan **${ahorro_est:,.2f} MXN**. "
        "Se recomienda establecer un presupuesto tope para fines de semana y compras vespertinas, "
        "y auditar los picos marcados por la regla de Tukey antes de comprometer ese ahorro."
    )

    with st.expander("Consultar tabla auditada desde DuckDB"):
        st.dataframe(
            df[[
                "id_registro", "fecha", "dia_semana", "hora_decimal",
                "categoria", "metodo_pago", "monto_mxn", "monto_limpio",
                "es_impulsivo", "anomalia_tukey", "perfil_gasto"
            ]],
            width="stretch",
        )

# --- PESTAÑA 2 ---
with tab2:
    st.markdown("### Estadística descriptiva y regla de Tukey (U2)")
    media_m = df["monto_limpio"].mean()
    mediana_m = df["monto_limpio"].median()
    std_m = df["monto_limpio"].std(ddof=1) if len(df) > 1 else 0.0
    rango_m = df["monto_limpio"].max() - df["monto_limpio"].min()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Media", f"${media_m:,.2f}")
    m2.metric("Mediana", f"${mediana_m:,.2f}")
    m3.metric("Desviación Estándar", f"${std_m:,.2f}")
    m4.metric("Rango", f"${rango_m:,.2f}")

    g_izq, g_der = st.columns(2)
    with g_izq:
        st.markdown("**Histograma de montos limpios**")
        fig_hist = px.histogram(
            df,
            x="monto_limpio",
            nbins=10,
            color=df["anomalia_tukey"].map({0: "Normal", 1: "Anomalía Tukey"}),
            labels={"monto_limpio": "Monto limpio (MXN)", "color": "Clasificación Tukey"},
        )
        st.plotly_chart(fig_hist, width="stretch")

    with g_der:
        st.markdown("**Diagrama de caja por subgrupo (Fin de semana vs. Entre semana)**")
        df_sub = df.copy()
        df_sub["periodo"] = df_sub["es_fin_semana"].map({1: "Fin de semana", 0: "Entre semana"})
        fig_box = px.box(
            df_sub,
            x="periodo",
            y="monto_limpio",
            color="periodo",
            points="all",
            labels={"periodo": "Periodo", "monto_limpio": "Monto limpio (MXN)"},
        )
        st.plotly_chart(fig_box, width="stretch")

    st.markdown(
        f"**Interpretación exploratoria (U2):** Con un límite superior de Tukey de "
        f"**${tukey_info['lim_sup']:.2f} MXN** ($Q_3 + 1.5 \\times \\text{{IQR}}$), las anomalías "
        "corresponden a salidas de ocio de mayor ticket que elevan la media por encima de la mediana. "
        "Al comparar subgrupos se observa mayor concentración de montos altos en fin de semana."
    )

    st.divider()
    st.markdown("### Preparación y limpieza: Antes vs. Después (U3)")
    st.dataframe(comparativa_u3.round(3), width="stretch")
    st.write(
        "**Justificación técnica (U3):** Se aplicó **imputación por mediana** por categoría para no sesgar "
        "los datos faltantes en efectivo por valores extremos; **capping (winsorización)** en el umbral superior "
        "de Tukey para acotar anomalías sin perder tamaño de muestra; y **estandarización Z-score** para "
        "equilibrar las escalas de monto y hora antes de ejecutar K-Means."
    )

# --- PESTAÑA 3 ---
with tab3:
    st.markdown("### Prueba t de Welch con intervalo de confianza al 95% (U4)")
    st.write(
        "- **Hipótesis nula ($H_0$):** El gasto promedio en fin de semana es igual al gasto promedio entre semana ($\\mu_{\\text{finde}} = \\mu_{\\text{semana}}$).\n"
        "- **Hipótesis alternativa ($H_1$):** El gasto promedio en fin de semana difiere del gasto promedio entre semana ($\\mu_{\\text{finde}} \\neq \\mu_{\\text{semana}}$)."
    )

    s_finde = df.loc[df["es_fin_semana"] == 1, "monto_limpio"]
    s_semana = df.loc[df["es_fin_semana"] == 0, "monto_limpio"]

    if len(s_finde) >= 2 and len(s_semana) >= 2:
        t_val, p_val = stats.ttest_ind(s_finde, s_semana, equal_var=False)
        dif = s_finde.mean() - s_semana.mean()
        ee = np.sqrt(s_finde.var(ddof=1) / len(s_finde) + s_semana.var(ddof=1) / len(s_semana))
        gl_w = (
            (s_finde.var(ddof=1) / len(s_finde) + s_semana.var(ddof=1) / len(s_semana)) ** 2
            / (
                ((s_finde.var(ddof=1) / len(s_finde)) ** 2) / (len(s_finde) - 1)
                + ((s_semana.var(ddof=1) / len(s_semana)) ** 2) / (len(s_semana) - 1)
            )
        )
        t_c = stats.t.ppf(0.975, df=max(gl_w, 1))
        ic_a, ic_b = dif - t_c * ee, dif + t_c * ee

        i1, i2, i3 = st.columns(3)
        i1.metric("Estadístico t (Welch)", f"{t_val:.3f}")
        i2.metric("Valor p", f"{p_val:.4f}")
        i3.metric("IC 95% diferencia", f"[${ic_a:.2f}, ${ic_b:.2f}]")

        decision = (
            "Se rechaza $H_0$ ($p < 0.05$): existe diferencia estadísticamente significativa entre fin de semana y días hábiles."
            if p_val < 0.05
            else "No se rechaza $H_0$ ($p \\geq 0.05$): con este subconjunto filtrado no hay evidencia suficiente de diferencia significativa."
        )
        st.write(f"**Decisión estadística:** {decision}")
    else:
        st.info("Selecciona filtros que incluyan al menos 2 registros en fin de semana y 2 entre semana.")

    st.divider()
    st.markdown("### Regresión lineal simple y correlación de Pearson: Hora vs. Monto (U4)")

    if len(df) >= 3 and df["hora_decimal"].nunique() > 1:
        lr = stats.linregress(df["hora_decimal"], df["monto_limpio"])
        r_val, p_r = stats.pearsonr(df["hora_decimal"], df["monto_limpio"])

        fig_reg = px.scatter(
            df,
            x="hora_decimal",
            y="monto_limpio",
            color="perfil_gasto",
            hover_data=["categoria", "dia_semana"],
            labels={"hora_decimal": "Hora del día (decimal)", "monto_limpio": "Monto limpio (MXN)"},
        )
        xs = np.linspace(df["hora_decimal"].min(), df["hora_decimal"].max(), 50)
        ys = lr.intercept + lr.slope * xs
        fig_reg.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", name="Recta OLS", line=dict(color="#111111", width=2))
        )
        st.plotly_chart(fig_reg, width="stretch")

        st.write(
            f"- **Pendiente:** {lr.slope:.2f} MXN/hora | **Intercepto:** {lr.intercept:.2f} MXN | **$R^2$:** {lr.rvalue ** 2:.3f}\n"
            f"- **Correlación de Pearson ($r$):** {r_val:.3f} (valor $p = {p_r:.4f}$)"
        )
    else:
        st.info("Se requieren al menos 3 registros con distintas horas para ajustar la regresión.")

    st.warning(
        "**Supuestos y limitaciones (U4):** La prueba de Welch asume independencia de observaciones y "
        "aproximación razonable de la media muestral; la regresión lineal asume relación lineal y varianza "
        "constante de residuos. **Importante: la correlación observada no implica causalidad.**"
    )

# --- PESTAÑA 4 ---
with tab4:
    st.markdown("### Selección de $k$ mediante coeficiente de silueta (U5)")

    if sil_info["scores"]:
        df_sil = pd.DataFrame([
            {"k": k_num, "silueta": round(val, 4)}
            for k_num, val in sil_info["scores"].items()
        ])
        s1, s2 = st.columns(2)
        with s1:
            fig_s = px.line(
                df_sil,
                x="k",
                y="silueta",
                markers=True,
                labels={"k": "Número de clústeres (k)", "silueta": "Coeficiente de silueta"},
            )
            st.plotly_chart(fig_s, width="stretch")
        with s2:
            fig_p = px.box(
                df,
                x="perfil_gasto",
                y="monto_limpio",
                color="perfil_gasto",
                labels={"perfil_gasto": "Perfil de gasto", "monto_limpio": "Monto limpio (MXN)"},
            )
            fig_p.update_layout(showlegend=False)
            st.plotly_chart(fig_p, width="stretch")

        st.write(
            f"**Justificación de $k$:** Se eligió **$k = {sil_info['mejor_k']}$** porque maximiza el "
            f"coeficiente de silueta (**{sil_info['scores'][sil_info['mejor_k']]:.3f}**), logrando la mejor "
            "cohesión interna y separación entre perfiles de consumo."
        )

    st.markdown("### Descripción y plan de acción por perfil (U5)")
    plan_acciones = {
        "Fuga de Alto Impacto (Picos)": (
            "Consumos de ticket alto concentrados en ocio/salidas. **Acción:** aplicar regla de pausa de "
            "24 horas y presupuesto máximo cerrado por salida."
        ),
        "Antojo Vespertino Impulsivo": (
            "Compras impulsivas por la tarde o noche. **Acción:** limitar el saldo disponible en tarjeta de "
            "débito o cartera digital a partir de las 15:00 h."
        ),
        "Impulso Diurno Frecuente": (
            "Pequeños gastos impulsivos durante el día. **Acción:** asignar una bolsa semanal fija en efectivo "
            "y suspender antojos al agotarla."
        ),
        "Gasto Operativo Planificado": (
            "Gastos recurrentes y necesarios (transporte, despensa, servicios). **Acción:** mantenerlos "
            "presupuestados como gasto fijo mensual sin recortes."
        ),
    }

    for perfil in sorted(df["perfil_gasto"].unique()):
        sub = df[df["perfil_gasto"] == perfil]
        accion = plan_acciones.get(
            perfil,
            "Monitorear frecuencia y monto promedio mensual y fijar una regla de control específica.",
        )
        st.markdown(
            f"- **{perfil}** ({len(sub)} registros, promedio ${sub['monto_limpio'].mean():.2f} MXN): {accion}"
        )