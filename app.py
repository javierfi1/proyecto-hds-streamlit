import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Optimizacion HDS", layout="wide")

# Constantes del modelo
R = 8.314          # J/(mol*K)
T_ALIM = 300.0     # K
DT_AD = 15.0       # K
S_LIM = 10.0       # ppm

# k0 calibrado para Xs(600 K) = 0.985 con Ea = 80000 J/mol y tau = 0.5 h
K0_BASE = -np.log(1.0 - 0.985) / (0.5 * np.exp(-80000.0 / (R * 600.0)))

# Valores iniciales para los controles y boton de reinicio
VALORES_BASE = {
    "Tin": 613.5,
    "eps": 0.90,
    "m": 100000.0,
    "S_in": 500.0,
    "Cp": 2.50,
    "Ea": 80000.0,
    "tau": 0.50,
    "mult_k0": 1.00,
    "n_t": 101,
    "n_eps": 31,
}

for clave, val in VALORES_BASE.items():
    if clave not in st.session_state:
        st.session_state[clave] = val


def reiniciar_controles():
    for clave, val in VALORES_BASE.items():
        st.session_state[clave] = val


def evaluar_hds(Tin, eps, m, S_in, Cp, Ea, k0, tau):
    k = k0 * np.exp(-Ea / (R * Tin))
    Xs = 1.0 - np.exp(-k * tau)
    S_out = S_in * (1.0 - Xs)

    T_efl = Tin + DT_AD * Xs
    T_int = T_ALIM + eps * (T_efl - T_ALIM)

    # No se recortan valores negativos porque representan excedente de calor
    Q_kjh = m * Cp * (Tin - T_int)
    Q_kw = Q_kjh / 3600.0
    factible = S_out <= S_LIM

    return {
        "Xs": Xs,
        "S_out": S_out,
        "T_efl": T_efl,
        "T_int": T_int,
        "Q_kjh": Q_kjh,
        "Q_kw": Q_kw,
        "factible": factible,
    }


@st.cache_data(show_spinner="Calculando malla y frontera de Pareto...")
def correr_optimizacion(n_t, n_eps, m, S_in, Cp, Ea, k0, tau):
    t_vec = np.linspace(550.0, 650.0, n_t)
    e_vec = np.linspace(0.60, 0.90, n_eps)
    TT, EE = np.meshgrid(t_vec, e_vec, indexing="ij")

    res = evaluar_hds(TT, EE, m, S_in, Cp, Ea, k0, tau)

    df_malla = pd.DataFrame({
        "Tin (K)": TT.ravel(),
        "eps": EE.ravel(),
        "Xs": res["Xs"].ravel(),
        "1 - Xs": (1.0 - res["Xs"]).ravel(),
        "S_out (ppm)": res["S_out"].ravel(),
        "T_efl (K)": res["T_efl"].ravel(),
        "T_int (K)": res["T_int"].ravel(),
        "Q_horno (kJ/h)": res["Q_kjh"].ravel(),
        "Q_horno (kW)": res["Q_kw"].ravel(),
        "Factible": res["factible"].ravel(),
    })

    df_fact = df_malla[df_malla["Factible"]].copy()
    if df_fact.empty:
        return df_malla, pd.DataFrame(), None

    # Filtrado de Pareto minimizando (1 - Xs) y Q_horno
    df_ord = df_fact.sort_values(by=["1 - Xs", "Q_horno (kW)"], ascending=[True, True])
    q_vals = df_ord["Q_horno (kW)"].to_numpy()
    no_dominado = np.zeros(len(q_vals), dtype=bool)
    min_q = np.inf
    for i, q in enumerate(q_vals):
        if q < min_q - 1e-12:
            no_dominado[i] = True
            min_q = q

    df_pareto = df_ord[no_dominado].sort_values(by="Tin (K)").reset_index(drop=True)

    # Normalizacion min-max y distancia perpendicular para el knee point
    f1 = df_pareto["1 - Xs"].to_numpy()
    f2 = df_pareto["Q_horno (kW)"].to_numpy()

    if len(df_pareto) > 1:
        r1 = f1.max() - f1.min()
        r2 = f2.max() - f2.min()
        u1 = (f1 - f1.min()) / r1 if r1 > 0 else np.zeros_like(f1)
        u2 = (f2 - f2.min()) / r2 if r2 > 0 else np.zeros_like(f2)

        p1 = np.array([u1[0], u2[0]])
        p2 = np.array([u1[-1], u2[-1]])
        v = p2 - p1
        norm_v = np.linalg.norm(v)

        if norm_v > 0:
            dist = np.abs(v[0] * (p1[1] - u2) - (p1[0] - u1) * v[1]) / norm_v
        else:
            dist = np.zeros_like(u1)

        df_pareto["u1_norm"] = u1
        df_pareto["u2_norm"] = u2
        df_pareto["dist_recta"] = dist
        idx_knee = int(np.argmax(dist))
    else:
        df_pareto["u1_norm"] = 0.0
        df_pareto["u2_norm"] = 0.0
        df_pareto["dist_recta"] = 0.0
        idx_knee = 0

    knee = df_pareto.iloc[idx_knee].to_dict()
    return df_malla, df_pareto, knee


@st.cache_data
def analizar_sensibilidad(t_ref, e_ref, m, S_in, Cp, Ea, k0, tau):
    ref = evaluar_hds(t_ref, e_ref, m, S_in, Cp, Ea, k0, tau)

    params = [
        ("Flujo masico (m)", "m", m, "kg/h"),
        ("Capacidad calorifica (Cp)", "Cp", Cp, "kJ/kg·K"),
        ("Azufre entrada (Sin)", "S_in", S_in, "ppm"),
        ("Energia de activacion (Ea)", "Ea", Ea, "J/mol"),
        ("Factor preexponencial (k0)", "k0", k0, "1/h"),
        ("Tiempo espacial (tau)", "tau", tau, "h"),
    ]

    filas = []
    for nombre, clave, val_base, unidad in params:
        for factor, etiq in [(0.90, "-10%"), (1.10, "+10%")]:
            args = {"m": m, "S_in": S_in, "Cp": Cp, "Ea": Ea, "k0": k0, "tau": tau}
            args[clave] = val_base * factor
            res = evaluar_hds(t_ref, e_ref, **args)

            dq = (res["Q_kw"] - ref["Q_kw"]) / abs(ref["Q_kw"]) * 100.0 if ref["Q_kw"] != 0 else 0.0
            ds = (res["S_out"] - ref["S_out"]) / ref["S_out"] * 100.0 if ref["S_out"] > 0 else 0.0

            filas.append({
                "Parametro": nombre,
                "Cambio": etiq,
                "Valor": f"{args[clave]:,.4g} {unidad}",
                "S_out (ppm)": round(float(res["S_out"]), 4),
                "Delta S_out (%)": round(float(ds), 2),
                "Q_horno (kJ/h)": round(float(res["Q_kjh"]), 0),
                "Q_horno (kW)": round(float(res["Q_kw"]), 2),
                "Delta Q_horno (%)": round(float(dq), 2),
                "Factible": "Si" if res["factible"] else "No",
            })

    return ref, pd.DataFrame(filas)


# Barra lateral
with st.sidebar:
    st.button("Restablecer valores base", on_click=reiniciar_controles, type="primary")

    st.header("Variables de decision")
    Tin_op = st.slider("Temperatura entrada reactor, Tin (K)", 550.0, 650.0, step=0.5, key="Tin")
    eps_op = st.slider("Efectividad intercambiador, ε", 0.60, 0.90, step=0.01, key="eps")

    st.divider()
    st.header("Parametros del modelo")
    with st.expander("Ajustar parametros", expanded=False):
        m_dot = st.number_input("Flujo masico, m (kg/h)", min_value=90000.0, max_value=110000.0, step=1000.0, key="m")
        S_in = st.number_input("Azufre alimentacion, Sin (ppm)", min_value=450.0, max_value=550.0, step=5.0, key="S_in")
        Cp = st.number_input("Capacidad calorifica, Cp (kJ/kg·K)", min_value=2.25, max_value=2.75, step=0.05, key="Cp")
        Ea = st.number_input("Energia de activacion, Ea (J/mol)", min_value=72000.0, max_value=88000.0, step=1000.0, key="Ea")
        tau = st.number_input("Tiempo espacial, τ (h)", min_value=0.45, max_value=0.