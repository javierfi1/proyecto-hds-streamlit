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
        tau = st.number_input("Tiempo espacial, τ (h)", min_value=0.45, max_value=0.55, step=0.01, key="tau")
        mult_k0 = st.slider("Multiplicador sobre k0 base", 0.90, 1.10, step=0.01, key="mult_k0")

    k0_actual = K0_BASE * mult_k0

    st.divider()
    st.header("Resolucion del Grid Search")
    n_t = st.slider("Puntos en Tin", 21, 201, step=20, key="n_t")
    n_eps = st.slider("Puntos en ε", 11, 61, step=10, key="n_eps")
    st.caption(f"Malla: {n_t} x {n_eps} = {n_t * n_eps:,} puntos (ΔT = {100/(n_t-1):.2f} K, Δε = {0.30/(n_eps-1):.3f})")


# Calculo principal
df_malla, df_pareto, knee = correr_optimizacion(n_t, n_eps, m_dot, S_in, Cp, Ea, k0_actual, tau)
op = evaluar_hds(Tin_op, eps_op, m_dot, S_in, Cp, Ea, k0_actual, tau)

st.title("Variación de parámetros en una unidad de hidrodesulfuración (HDS)")
st.caption("Modelo simplificado de hidrodesulfuracion de nafta (E-101, H-101, R-101, V-101, K-101).")

if op["factible"]:
    st.success(f"Cumple especificacion: S_out = {op['S_out']:.4f} ppm <= {S_LIM:.0f} ppm (Tin = {Tin_op:.1f} K, ε = {eps_op:.2f})")
else:
    st.error(f"Fuera de especificacion: S_out = {op['S_out']:.2f} ppm > {S_LIM:.0f} ppm (Tin = {Tin_op:.1f} K, ε = {eps_op:.2f})")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Conversion (Xs)", f"{op['Xs']*100:.3f} %")
c2.metric("Azufre salida (Sout)", f"{op['S_out']:.3f} ppm", f"{op['S_out'] - S_LIM:+.2f} ppm", delta_color="inverse")
c3.metric("Carga horno (Qhorno)", f"{op['Q_kw']:,.2f} kW", f"{op['Q_kjh']:,.0f} kJ/h", delta_color="off")
c4.metric("Salida E-101 (Tint)", f"{op['T_int']:.2f} K", f"Tefluente: {op['T_efl']:.2f} K", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs([
    "Pareto y Knee Point",
    "Region Factible",
    "Sensibilidad (±10%)",
    "Validacion y Modelo",
])

# Pestana 1: Pareto y Knee Point
with tab1:
    if df_pareto.empty or knee is None:
        st.warning("No hay puntos factibles en el dominio con los parametros actuales.")
    else:
        col_g, col_k = st.columns([2.3, 1], gap="large")
        df_fact = df_malla[df_malla["Factible"]]

        with col_g:
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(
                x=df_fact["Xs"] * 100.0,
                y=df_fact["Q_horno (kW)"],
                mode="markers",
                name="Factibles dominados",
                marker=dict(color="rgba(59, 130, 246, 0.35)", size=5),
                customdata=df_fact[["Tin (K)", "eps", "S_out (ppm)"]].to_numpy(),
                hovertemplate="Tin: %{customdata[0]:.1f} K<br>ε: %{customdata[1]:.2f}<br>Sout: %{customdata[2]:.3f} ppm<br>Q: %{y:.1f} kW<extra></extra>",
            ))
            fig_p.add_trace(go.Scatter(
                x=df_pareto["Xs"] * 100.0,
                y=df_pareto["Q_horno (kW)"],
                mode="lines+markers",
                name="Frontera de Pareto",
                line=dict(color="#ef4444", width=2.5),
                marker=dict(color="#ef4444", size=6),
                customdata=df_pareto[["Tin (K)", "eps", "S_out (ppm)"]].to_numpy(),
                hovertemplate="<b>Pareto</b><br>Tin: %{customdata[0]:.2f} K<br>ε: %{customdata[1]:.2f}<br>Sout: %{customdata[2]:.4f} ppm<br>Q: %{y:.2f} kW<extra></extra>",
            ))
            fig_p.add_trace(go.Scatter(
                x=[knee["Xs"] * 100.0],
                y=[knee["Q_horno (kW)"]],
                mode="markers",
                name="Knee Point",
                marker=dict(color="#22c55e", size=15, symbol="star", line=dict(color="black", width=1)),
                hovertemplate=f"<b>Knee Point</b><br>Tin: {knee['Tin (K)']:.2f} K<br>ε: {knee['eps']:.2f}<br>Sout: {knee['S_out (ppm)']:.4f} ppm<br>Q: {knee['Q_horno (kW)']:.2f} kW<extra></extra>",
            ))
            fig_p.add_trace(go.Scatter(
                x=[op["Xs"] * 100.0],
                y=[op["Q_kw"]],
                mode="markers",
                name="Punto actual",
                marker=dict(color="#f59e0b", size=12, symbol="diamond", line=dict(color="white", width=1)),
            ))
            fig_p.update_layout(
                title="Frontera de Pareto: Conversion vs Carga Termica",
                xaxis_title="Conversion de azufre, Xs (%)",
                yaxis_title="Carga termica, Qhorno (kW)",
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                margin=dict(t=50, b=85),
                height=460,
            )
            st.plotly_chart(fig_p, width="stretch")

        with col_k:
            with st.container(border=True):
                st.subheader("Knee Point")
                st.metric("Tin optima", f"{knee['Tin (K)']:.2f} K")
                st.metric("Efectividad optima, ε", f"{knee['eps']:.2f}")
                st.metric("Conversion / Azufre", f"{knee['Xs']*100:.4f} %", f"Sout: {knee['S_out (ppm)']:.4f} ppm", delta_color="off")
                st.metric("Carga termica", f"{knee['Q_horno (kW)']:,.2f} kW", f"{knee['Q_horno (kJ/h)']:,.0f} kJ/h", delta_color="off")

            st.caption(
                f"Factibles: {len(df_fact)/len(df_malla)*100:.2f}% de la malla "
                f"({len(df_pareto)} puntos en la frontera)."
            )

        # Grafico normalizado y puntos representativos
        col_n, col_r = st.columns([1.2, 1.8], gap="large")
        with col_n:
            fig_n = go.Figure()
            fig_n.add_trace(go.Scatter(
                x=df_pareto["u2_norm"],
                y=df_pareto["u1_norm"],
                mode="lines+markers",
                name="Frontera normalizada",
                line=dict(color="#ef4444", width=2.5),
                marker=dict(size=5),
            ))
            fig_n.add_trace(go.Scatter(
                x=[df_pareto["u2_norm"].iloc[0], df_pareto["u2_norm"].iloc[-1]],
                y=[df_pareto["u1_norm"].iloc[0], df_pareto["u1_norm"].iloc[-1]],
                mode="lines",
                name="Recta entre extremos",
                line=dict(color="#94a3b8", dash="dash"),
            ))
            fig_n.add_trace(go.Scatter(
                x=[knee["u2_norm"]],
                y=[knee["u1_norm"]],
                mode="markers",
                name="Knee Point",
                marker=dict(color="#22c55e", size=14, symbol="star", line=dict(color="black", width=1)),
            ))
            fig_n.update_layout(
                title="Normalizacion Min-Max (minimizar ambos)",
                xaxis_title="Qhorno normalizado",
                yaxis_title="(1 - Xs) normalizado",
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                margin=dict(t=45, b=85),
                height=370,
            )
            st.plotly_chart(fig_n, width="stretch")

        with col_r:
            st.markdown("**Puntos representativos de la frontera**")
            p_min = df_pareto.iloc[0]
            p_max = df_pareto.iloc[-1]
            df_rep = pd.DataFrame([
                {
                    "Punto": "Minima carga termica",
                    "Tin (K)": round(p_min["Tin (K)"], 2),
                    "eps": round(p_min["eps"], 2),
                    "Xs (%)": round(p_min["Xs"] * 100, 4),
                    "S_out (ppm)": round(p_min["S_out (ppm)"], 4),
                    "Q_horno (kJ/h)": round(p_min["Q_horno (kJ/h)"], 0),
                    "Q_horno (kW)": round(p_min["Q_horno (kW)"], 2),
                },
                {
                    "Punto": "Knee Point",
                    "Tin (K)": round(knee["Tin (K)"], 2),
                    "eps": round(knee["eps"], 2),
                    "Xs (%)": round(knee["Xs"] * 100, 4),
                    "S_out (ppm)": round(knee["S_out (ppm)"], 4),
                    "Q_horno (kJ/h)": round(knee["Q_horno (kJ/h)"], 0),
                    "Q_horno (kW)": round(knee["Q_horno (kW)"], 2),
                },
                {
                    "Punto": "Maxima conversion",
                    "Tin (K)": round(p_max["Tin (K)"], 2),
                    "eps": round(p_max["eps"], 2),
                    "Xs (%)": round(p_max["Xs"] * 100, 4),
                    "S_out (ppm)": round(p_max["S_out (ppm)"], 4),
                    "Q_horno (kJ/h)": round(p_max["Q_horno (kJ/h)"], 0),
                    "Q_horno (kW)": round(p_max["Q_horno (kW)"], 2),
                },
            ])
            st.dataframe(df_rep, hide_index=True, width="stretch")

            with st.expander("Estudio opcional: efecto del precio de la energia"):
                ce1, ce2 = st.columns(2)
                precio = ce1.slider("Precio energia (USD/kWh)", 0.01, 0.25, 0.06, step=0.01)
                horas = ce2.number_input("Horas anuales (h/año)", 1000, 8760, 8000, step=500)
                costo_knee = knee["Q_horno (kW)"] * precio * horas
                costo_min = p_min["Q_horno (kW)"] * precio * horas
                costo_max = p_max["Q_horno (kW)"] * precio * horas
                st.write(
                    f"Costo anual en el Knee Point: **${costo_knee:,.0f} USD/año** "
                    f"(rango en la frontera: ${costo_min:,.0f} – ${costo_max:,.0f} USD/año)."
                )
                st.caption(
                    "Nota: la posicion geometrica del knee point no cambia al variar el precio de la energia "
                    "porque multiplicar Qhorno por una constante se cancela al normalizar min-max."
                )

        with st.expander("Ver y descargar tabla completa de Pareto"):
            cols_p = ["Tin (K)", "eps", "Xs", "S_out (ppm)", "Q_horno (kJ/h)", "Q_horno (kW)", "dist_recta"]
            st.dataframe(df_pareto[cols_p], hide_index=True, width="stretch")
            st.download_button(
                "Descargar Pareto (CSV)",
                data=df_pareto[cols_p].to_csv(index=False).encode("utf-8"),
                file_name="pareto_hds.csv",
                mime="text/csv",
            )

# Pestana 2: Region factible (Tin vs eps)
with tab2:
    st.subheader("Mapa de factibilidad en el espacio de decision (Tin, ε)")
    df_fact_dom = df_malla[df_malla["Factible"]]

    fig_dom = px.scatter(
        df_malla,
        x="Tin (K)",
        y="eps",
        color="Q_horno (kW)",
        symbol="Factible",
        symbol_map={True: "circle", False: "x"},
        color_continuous_scale="Viridis",
        labels={"eps": "Efectividad, ε", "Factible": "Cumple Sout <= 10 ppm"},
    )
    if not df_fact_dom.empty:
        t_crit = df_fact_dom["Tin (K)"].min()
        fig_dom.add_vline(
            x=t_crit,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Tin min ≈ {t_crit:.1f} K",
        )
    if knee is not None:
        fig_dom.add_trace(go.Scatter(
            x=[knee["Tin (K)"]],
            y=[knee["eps"]],
            mode="markers",
            name="Knee Point",
            marker=dict(color="#22c55e", size=15, symbol="star", line=dict(color="black", width=1)),
        ))
    fig_dom.update_layout(
        height=480,
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        margin=dict(b=90),
    )
    st.plotly_chart(fig_dom, width="stretch")

# Pestana 3: Sensibilidad
with tab3:
    opciones = ["Knee Point", "Punto actual de la barra lateral"] if knee is not None else ["Punto actual de la barra lateral"]
    modo_ref = st.radio("Evaluar sensibilidad alrededor de:", opciones, horizontal=True)

    if modo_ref == "Knee Point" and knee is not None:
        t_ref, e_ref = float(knee["Tin (K)"]), float(knee["eps"])
    else:
        t_ref, e_ref = Tin_op, eps_op

    ref_s, df_sens = analizar_sensibilidad(t_ref, e_ref, m_dot, S_in, Cp, Ea, k0_actual, tau)
    st.caption(
        f"Referencia: Tin = {t_ref:.2f} K, ε = {e_ref:.2f} | "
        f"Sout = {ref_s['S_out']:.4f} ppm | Qhorno = {ref_s['Q_kw']:,.2f} kW"
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        fig_sq = px.bar(
            df_sens,
            y="Parametro",
            x="Delta Q_horno (%)",
            color="Cambio",
            barmode="group",
            orientation="h",
            title="Efecto en Qhorno (%)",
            color_discrete_map={"-10%": "#38bdf8", "+10%": "#f59e0b"},
        )
        st.plotly_chart(fig_sq, width="stretch")

    with col_s2:
        escala_log = st.checkbox("Escala logaritmica en Sout", value=False)
        fig_ss = px.bar(
            df_sens,
            y="Parametro",
            x="S_out (ppm)",
            color="Cambio",
            barmode="group",
            orientation="h",
            title="Efecto en Sout (ppm)",
            color_discrete_map={"-10%": "#38bdf8", "+10%": "#ef4444"},
            log_x=escala_log,
        )
        fig_ss.add_vline(x=S_LIM, line_dash="dash", line_color="#f59e0b", annotation_text="10 ppm")
        st.plotly_chart(fig_ss, width="stretch")

    st.dataframe(df_sens, hide_index=True, width="stretch")
    st.download_button(
        "Descargar sensibilidad (CSV)",
        data=df_sens.to_csv(index=False).encode("utf-8"),
        file_name="sensibilidad_hds.csv",
        mime="text/csv",
    )

# Pestana 4: Validacion y modelo
with tab4:
    st.subheader("Sanity checks (parametros base)")
    sc1 = evaluar_hds(650.0, 0.90, 100000.0, 500.0, 2.5, 80000.0, K0_BASE, 0.5)
    sc2 = evaluar_hds(550.0, 0.75, 100000.0, 500.0, 2.5, 80000.0, K0_BASE, 0.5)
    sc3 = evaluar_hds(600.0, 1.00, 100000.0, 500.0, 2.5, 80000.0, K0_BASE, 0.5)

    df_sc = pd.DataFrame([
        {
            "Caso": "1) Tin=650 K, eps=0.90",
            "Xs": float(sc1["Xs"]),
            "S_out (ppm)": float(sc1["S_out"]),
            "Factible": "Si" if sc1["factible"] else "No",
            "T_efl (K)": round(sc1["T_efl"], 2),
            "T_int (K)": round(sc1["T_int"], 2),
            "Q_horno (kJ/h)": round(sc1["Q_kjh"], 1),
            "Q_horno (kW)": round(sc1["Q_kw"], 2),
        },
        {
            "Caso": "2) Tin=550 K, eps=0.75",
            "Xs": float(sc2["Xs"]),
            "S_out (ppm)": float(sc2["S_out"]),
            "Factible": "Si" if sc2["factible"] else "No",
            "T_efl (K)": round(sc2["T_efl"], 2),
            "T_int (K)": round(sc2["T_int"], 2),
            "Q_horno (kJ/h)": round(sc2["Q_kjh"], 1),
            "Q_horno (kW)": round(sc2["Q_kw"], 2),
        },
        {
            "Caso": "3) Limite eps -> 1 (Tin=600 K)",
            "Xs": float(sc3["Xs"]),
            "S_out (ppm)": float(sc3["S_out"]),
            "Factible": "Si" if sc3["factible"] else "No",
            "T_efl (K)": round(sc3["T_efl"], 2),
            "T_int (K)": round(sc3["T_int"], 2),
            "Q_horno (kJ/h)": round(sc3["Q_kjh"], 1),
            "Q_horno (kW)": round(sc3["Q_kw"], 2),
        },
    ])
    st.dataframe(
        df_sc,
        hide_index=True,
        width="stretch",
        column_config={
            "Xs": st.column_config.NumberColumn(format="%.6f"),
            "S_out (ppm)": st.column_config.NumberColumn(format="%.6f"),
        },
    )

    st.subheader("Resumen de la malla actual")
    frac = df_malla["Factible"].mean() * 100.0
    m1, m2 = st.columns(2)
    m1.metric("Fraccion factible", f"{frac:.2f} %", f"{int(df_malla['Factible'].sum())} / {len(df_malla)} puntos")
    m2.metric("Rango Sout (malla completa)", f"{df_malla['S_out (ppm)'].min():.4f} – {df_malla['S_out (ppm)'].max():.2f} ppm")

    m3, m4 = st.columns(2)
    if df_malla["Factible"].any():
        qf_kw = df_malla.loc[df_malla["Factible"], "Q_horno (kW)"]
        qf_kjh = df_malla.loc[df_malla["Factible"], "Q_horno (kJ/h)"]
        m3.metric("Rango Qhorno factible (kW)", f"{qf_kw.min():,.2f} – {qf_kw.max():,.2f} kW")
        m4.metric("Rango Qhorno factible (kJ/h)", f"{qf_kjh.min():,.0f} – {qf_kjh.max():,.0f} kJ/h")
    else:
        m3.metric("Rango Qhorno factible (kW)", "Sin factibles")
        m4.metric("Rango Qhorno factible (kJ/h)", "Sin factibles")

    with st.expander("Ecuaciones del modelo"):
        st.latex(r"k(T) = k_0 \exp\left(-\frac{E_a}{RT}\right), \quad X_S(T_{in}) = 1 - \exp[-k(T_{in})\tau], \quad S_{out} = S_{in}(1 - X_S)")
        st.latex(r"\Delta T_{ad} = 15 X_S, \quad T_{efluente} = T_{in} + \Delta T_{ad}")
        st.latex(r"T_{intercambiador} = T_{alimentacion} + \varepsilon(T_{efluente} - T_{alimentacion}), \quad Q_{horno} = \dot{m} C_p (T_{in} - T_{intercambiador})")
        st.write(f"Factor preexponencial base calibrado: $k_0 = {K0_BASE:.5e}\\text{{ h}}^{{-1}}$")