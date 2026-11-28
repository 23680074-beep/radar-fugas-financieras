from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "bitacora_consumo.csv"
DB_PATH = BASE_DIR / "data" / "fugas_financieras.duckdb"


def _etiquetar_perfil(centroide: pd.Series) -> str:
    if centroide["monto_limpio"] >= 180:
        return "Fuga de Alto Impacto (Picos)"
    if centroide["es_impulsivo"] >= 0.6 and centroide["hora_decimal"] >= 15.0:
        return "Antojo Vespertino Impulsivo"
    if centroide["es_impulsivo"] >= 0.5:
        return "Impulso Diurno Frecuente"
    return "Gasto Operativo Planificado"


def ejecutar_flujo() -> dict:
    df = pd.read_csv(CSV_PATH)
    df["monto_mxn"] = pd.to_numeric(df["monto_mxn"], errors="coerce")
    df["hora_decimal"] = pd.to_numeric(df["hora_decimal"], errors="coerce")
    df["es_impulsivo"] = pd.to_numeric(df["es_impulsivo"], errors="coerce").fillna(0).astype(int)

    df["es_fin_semana"] = (
        df["dia_semana"].astype(str).str.lower().str.strip().isin(["sabado", "sábado", "domingo"]).astype(int)
    )

    # U3: Imputación por mediana por categoría (respaldo mediana global)
    med_global = df["monto_mxn"].median()
    med_cat = df.groupby("categoria")["monto_mxn"].transform("median")
    df["monto_imputado"] = df["monto_mxn"].fillna(med_cat).fillna(med_global)

    # U2 y U3: Regla de Tukey (IQR) y Capping (Winsorización)
    q1 = float(df["monto_imputado"].quantile(0.25))
    q3 = float(df["monto_imputado"].quantile(0.75))
    iqr = q3 - q1
    lim_sup = q3 + 1.5 * iqr if iqr > 0 else float(df["monto_imputado"].max())
    lim_inf = max(0.0, q1 - 1.5 * iqr) if iqr > 0 else 0.0

    df["anomalia_tukey"] = ((df["monto_imputado"] > lim_sup) | (df["monto_imputado"] < lim_inf)).astype(int)
    df["monto_limpio"] = df["monto_imputado"].clip(lower=lim_inf, upper=lim_sup)

    # U3: Estandarización Z-score
    scaler = StandardScaler()
    df["monto_z"] = scaler.fit_transform(df[["monto_limpio"]]).ravel()
    df["hora_z"] = scaler.fit_transform(df[["hora_decimal"]]).ravel()

    # U5: K-Means con selección de k por coeficiente de silueta
    X_mat = np.column_stack([
        df["monto_z"].to_numpy(),
        df["hora_z"].to_numpy(),
        df["es_impulsivo"].to_numpy(),
    ])
    siluetas = {}
    max_k = min(5, len(df) - 1)
    for k in range(2, max_k + 1):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas = km_tmp.fit_predict(X_mat)
        if len(np.unique(etiquetas)) > 1:
            siluetas[k] = float(silhouette_score(X_mat, etiquetas))

    mejor_k = max(siluetas, key=siluetas.get) if siluetas else 3
    km_final = KMeans(n_clusters=mejor_k, random_state=42, n_init=10)
    df["cluster_id"] = km_final.fit_predict(X_mat)

    medias_cluster = df.groupby("cluster_id")[["monto_limpio", "hora_decimal", "es_impulsivo"]].mean()
    usados = set()
    mapa_nombres = {}
    for cid, fila in medias_cluster.iterrows():
        base = _etiquetar_perfil(fila)
        nombre = base
        idx = 2
        while nombre in usados:
            nombre = f"{base} ({idx})"
            idx += 1
        usados.add(nombre)
        mapa_nombres[cid] = nombre

    df["perfil_gasto"] = df["cluster_id"].map(mapa_nombres)

    # Persistencia y consulta en DuckDB
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.register("tabla_temporal", df)
    con.execute("CREATE OR REPLACE TABLE consumo_auditado AS SELECT * FROM tabla_temporal")
    df_sql = con.execute("SELECT * FROM consumo_auditado ORDER BY id_registro").df()
    con.close()

    # U3: Comparativa Antes vs Después
    comparativa_u3 = pd.DataFrame([
        {
            "Etapa": "1. Crudo (con nulos y extremos)",
            "Registros_Validos": int(df["monto_mxn"].notna().sum()),
            "Nulos": int(df["monto_mxn"].isna().sum()),
            "Media_MXN": float(df["monto_mxn"].mean()),
            "Mediana_MXN": float(df["monto_mxn"].median()),
            "Desv_Est_MXN": float(df["monto_mxn"].std(ddof=1)),
            "Rango_MXN": float(df["monto_mxn"].max() - df["monto_mxn"].min()),
        },
        {
            "Etapa": "2. Limpio (mediana + capping Tukey)",
            "Registros_Validos": int(df_sql["monto_limpio"].notna().sum()),
            "Nulos": int(df_sql["monto_limpio"].isna().sum()),
            "Media_MXN": float(df_sql["monto_limpio"].mean()),
            "Mediana_MXN": float(df_sql["monto_limpio"].median()),
            "Desv_Est_MXN": float(df_sql["monto_limpio"].std(ddof=1)),
            "Rango_MXN": float(df_sql["monto_limpio"].max() - df_sql["monto_limpio"].min()),
        },
    ])

    # U4: Inferencia global (Fin de semana vs Entre semana)
    g_finde = df_sql.loc[df_sql["es_fin_semana"] == 1, "monto_limpio"]
    g_semana = df_sql.loc[df_sql["es_fin_semana"] == 0, "monto_limpio"]

    t_stat, p_val_t = stats.ttest_ind(g_finde, g_semana, equal_var=False)
    dif_m = float(g_finde.mean() - g_semana.mean())
    ee = float(np.sqrt(g_finde.var(ddof=1) / len(g_finde) + g_semana.var(ddof=1) / len(g_semana)))
    gl = (
        (g_finde.var(ddof=1) / len(g_finde) + g_semana.var(ddof=1) / len(g_semana)) ** 2
        / (
            ((g_finde.var(ddof=1) / len(g_finde)) ** 2) / max(len(g_finde) - 1, 1)
            + ((g_semana.var(ddof=1) / len(g_semana)) ** 2) / max(len(g_semana) - 1, 1)
        )
    )
    t_crit = stats.t.ppf(0.975, df=max(gl, 1))
    ic_inf = float(dif_m - t_crit * ee)
    ic_sup = float(dif_m + t_crit * ee)

    reg = stats.linregress(df_sql["hora_decimal"], df_sql["monto_limpio"])
    r_pear, p_pear = stats.pearsonr(df_sql["hora_decimal"], df_sql["monto_limpio"])

    return {
        "df": df_sql,
        "comparativa_u3": comparativa_u3,
        "tukey": {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lim_sup": lim_sup,
            "n_anomalias": int(df_sql["anomalia_tukey"].sum()),
        },
        "silueta": {
            "scores": siluetas,
            "mejor_k": int(mejor_k),
        },
        "inferencia": {
            "media_finde": float(g_finde.mean()),
            "media_semana": float(g_semana.mean()),
            "t_stat": float(t_stat),
            "p_val_t": float(p_val_t),
            "ic_inf": ic_inf,
            "ic_sup": ic_sup,
            "pendiente": float(reg.slope),
            "intercepto": float(reg.intercept),
            "r2": float(reg.rvalue ** 2),
            "pearson_r": float(r_pear),
            "pearson_p": float(p_pear),
        },
    }


if __name__ == "__main__":
    res = ejecutar_flujo()
    print("Base DuckDB creada. Mejor k:", res["silueta"]["mejor_k"])
    print(res["comparativa_u3"].to_string(index=False))