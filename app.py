import inspect
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from filter_engine import synthesize_lc, compute_bode, scale_time_axis
from schematic import draw_filter_schematic
from ansys_export import generate_lc_ansys_circuit_netlist

st.set_page_config(page_title="Projeto de Filtros LC", layout="wide")
st.title("Projeto de Filtros Passivos LC (Ordem 1 a 9)")

FILTER_INFO = {
    "Passa-Baixa": "Permite a passagem de sinais abaixo da frequência de corte (fc) e atenua frequências superiores. Muito usado para rejeição de harmônicos e anti-aliasing.",
    "Passa-Alta": "Permite a passagem de sinais acima da frequência de corte (fc) e bloqueia componentes de baixa frequência ou ruído DC.",
    "Passa-Faixa": "Seleciona apenas uma banda específica entre f1 e f2, atenuando tudo abaixo de f1 e acima de f2. Essencial em estágios de RF e seleção de canais.",
    "Rejeita-Faixa": "Atenua uma faixa específica de interferência entre f1 e f2, permitindo a passagem das frequências fora desse intervalo (filtro Notch/Band-Stop).",
}

RESPONSE_INFO = {
    "Butterworth": "Resposta maximamente plana na faixa passante (sem ripple). Oferece transição suave e bom compromisso geral entre seletividade e fase.",
    "Chebyshev Tipo I": "Transição mais abrupta que o Butterworth para a mesma ordem, ao custo de ondulação (ripple) controlada na faixa passante.",
    "Chebyshev Tipo II": "Faixa passante maximamente plana e ondulação na faixa de rejeição, gerada por zeros de transmissão finitos.",
    "Bessel": "Otimizado para atraso de grupo constante (fase linear), preservando a forma de onda de pulsos sem overshoot, porém com transição mais lenta.",
    "Elíptico (Cauer)": "Maior seletividade possível para uma dada ordem, apresentando ripple tanto na faixa passante quanto na faixa de rejeição.",
}

UNIT_FACTORS = {
    "Hz": 1.0,
    "kHz": 1e3,
    "MHz": 1e6,
    "GHz": 1e9,
}


def add_cutoff_markers(ax, f_arr, y_arr, f1, f2, scale, freq_unit, y_unit):
    """Adiciona linha vertical, ponto na curva e rótulo na(s) frequência(s) de corte."""
    x_arr = f_arr / scale
    cutoffs = [("fc", f1 / scale)] if f2 is None else [("f1", f1 / scale), ("f2", f2 / scale)]

    for name, f_cut in cutoffs:
        if x_arr[0] <= f_cut <= x_arr[-1]:
            y_val = float(np.interp(f_cut, x_arr, y_arr))
            ax.axvline(f_cut, color="dimgray", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.plot(f_cut, y_val, marker="o", color="crimson", markersize=7, zorder=5)
            ax.annotate(
                f"{name} = {f_cut:.3g} {freq_unit}\n({y_val:.2f} {y_unit})",
                xy=(f_cut, y_val),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="crimson",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="crimson", alpha=0.85),
            )


def safe_compute_bode(filter_type, resp, order, f1, f2, ripple_db, stopband_db, decades):
    """Chama compute_bode com compatibilidade para 'Chebyshev' ou 'Chebyshev Tipo I'."""
    try:
        return compute_bode(filter_type, resp, order, f1, f2, ripple_db, stopband_db, decades=decades)
    except ValueError:
        if resp == "Chebyshev Tipo I":
            return compute_bode(filter_type, "Chebyshev", order, f1, f2, ripple_db, stopband_db, decades=decades)
        raise


with st.sidebar:
    st.header("Parâmetros do Filtro")
    filter_type = st.selectbox("1. Tipo de Filtro", list(FILTER_INFO.keys()))
    response_type = st.selectbox("2. Tipo de Resposta", list(RESPONSE_INFO.keys()))
    order = st.slider("3. Ordem do Filtro (N)", min_value=1, max_value=9, value=5)
    z0 = st.number_input("Impedância Característica Z0 (Ω)", min_value=1.0, value=50.0)

    cauer_type = "Cauer I"
    if response_type in ["Elíptico (Cauer)", "Chebyshev Tipo II"]:
        cauer_type = st.radio(
            "Topologia Cauer",
            ["Cauer I (Pi / Shunt-first)", "Cauer II (T / Série-first)"],
        )
        first_element = "Shunt" if cauer_type.startswith("Cauer I") else "Série"
    else:
        topology_labels = {
            "Passa-Baixa": ["Série (Indutor em série - Topologia T)", "Shunt (Capacitor em paralelo - Topologia Pi)"],
            "Passa-Alta": ["Série (Capacitor em série - Topologia T)", "Shunt (Indutor em paralelo - Topologia Pi)"],
            "Passa-Faixa": ["Série (LC em série - Topologia T)", "Shunt (LC em paralelo - Topologia Pi)"],
            "Rejeita-Faixa": ["Série (LC paralelo em série - Topologia T)", "Shunt (LC série em paralelo - Topologia Pi)"],
        }
        first_element = st.radio("Primeiro Elemento", topology_labels[filter_type])

    st.divider()
    st.subheader("Frequências de Corte")
    freq_unit = st.selectbox("Unidade de Frequência", list(UNIT_FACTORS.keys()), index=3)
    scale = UNIT_FACTORS[freq_unit]

    if filter_type in ["Passa-Baixa", "Passa-Alta"]:
        f1_in = st.number_input(f"Frequência de Corte fc ({freq_unit})", min_value=0.001, value=2.4, format="%.3f")
        f1 = f1_in * scale
        f2 = None
    else:
        f1_in = st.number_input(f"Corte Inferior f1 ({freq_unit})", min_value=0.001, value=2.4, format="%.3f")
        f2_in = st.number_input(f"Corte Superior f2 ({freq_unit})", min_value=f1_in + 0.001, value=2.5, format="%.3f")
        f1 = f1_in * scale
        f2 = f2_in * scale

    ripple_db = 0.5
    stopband_db = 40.0
    if response_type in ["Chebyshev Tipo I", "Elíptico (Cauer)"]:
        ripple_db = st.number_input("Ripple na Faixa Passante (dB)", min_value=0.01, max_value=3.0, value=0.5)
    if response_type in ["Chebyshev Tipo II", "Elíptico (Cauer)"]:
        stopband_db = st.number_input("Atenuação na Rejeição (dB)", min_value=10.0, max_value=120.0, value=40.0)

# 1. Detalhamento técnico
st.info(f"**{filter_type}:** {FILTER_INFO[filter_type]}")
st.info(f"**Resposta {response_type}:** {RESPONSE_INFO[response_type]}")

synth_params = inspect.signature(synthesize_lc).parameters
if "cauer_type" in synth_params:
    result = synthesize_lc(
        filter_type, response_type, order, z0, f1, f2,
        ripple_db, stopband_db, first_element, cauer_type.split(" (")[0],
    )
else:
    resp_compat = "Chebyshev" if response_type == "Chebyshev Tipo I" else response_type
    result = synthesize_lc(filter_type, resp_compat, order, z0, f1, f2, ripple_db, first_element)

# 2. Esquemático do Circuito
if result["components"]:
    st.subheader("Esquemático do Circuito")
    schem_fig = draw_filter_schematic(result["components"], z0, result["r_load"])
    st.pyplot(schem_fig, use_container_width=True)
    plt.close(schem_fig)

st.divider()

# 3. Componentes Calculados (L e C)
st.subheader("Componentes Calculados (L e C)")
st.caption(f"Fonte (Rs): {z0:.2f} Ω | Carga (RL): {result['r_load']:.2f} Ω")
if result["note"]:
    st.warning(result["note"])
else:
    df_all = pd.DataFrame(result["components"])
    pref_cols = ["Componente", "Ramo", "g_k (Função)", "Sem Frequência (ω=1)", "Valor Final"]
    show_cols = [c for c in pref_cols if c in df_all.columns] or ["Estágio", "Ramo", "Tipo", "Valor"]
    st.dataframe(df_all[show_cols], use_container_width=True, hide_index=True)

st.divider()

# 4. Análise em Frequência
st.subheader(f"Análise em Frequência ({freq_unit})")

compare = st.checkbox("Comparar respostas (Butterworth, Chebyshev Tipo I e Bessel)", value=True)
zoom_decades = st.slider(
    "Zoom do Eixo X (décadas em torno da frequência central — menor valor = mais zoom)",
    min_value=0.1, max_value=3.0, value=1.5, step=0.1,
)
x_scale_mode = st.radio("Escala do Eixo X", ["Logarítmica", "Linear"], horizontal=True)

freqs, mag_db, phase_deg, gd_s = safe_compute_bode(
    filter_type, response_type, order, f1, f2, ripple_db, stopband_db, zoom_decades
)

responses_to_plot = ["Butterworth", "Chebyshev Tipo I", "Bessel"] if compare else [response_type]
if compare and response_type not in responses_to_plot:
    responses_to_plot.append(response_type)

curves = {}
for resp in responses_to_plot:
    if resp == response_type:
        curves[resp] = (freqs, mag_db, phase_deg, gd_s)
    else:
        curves[resp] = safe_compute_bode(
            filter_type, resp, order, f1, f2, ripple_db, stopband_db, zoom_decades
        )

plot_fn = (
    (lambda ax, x, y, **kw: ax.semilogx(x, y, **kw))
    if x_scale_mode == "Logarítmica"
    else (lambda ax, x, y, **kw: ax.plot(x, y, **kw))
)

tab_mag, tab_phase, tab_gd = st.tabs(["Magnitude (dB)", "Fase (°)", "Atraso de Grupo"])

with tab_mag:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for resp, (f_arr, m_arr, _, _) in curves.items():
        lw = 2.4 if resp == response_type else 1.4
        ls = "-" if resp == response_type else "--"
        plot_fn(ax, f_arr / scale, m_arr, linewidth=lw, linestyle=ls, label=resp)
    ax.axhline(-3.0, color="red", linestyle=":", linewidth=1.0, label="-3 dB")
    add_cutoff_markers(ax, freqs, mag_db, f1, f2, scale, freq_unit, "dB")
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-80, 5)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_phase:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for resp, (f_arr, _, p_arr, _) in curves.items():
        lw = 2.4 if resp == response_type else 1.4
        ls = "-" if resp == response_type else "--"
        plot_fn(ax, f_arr / scale, p_arr, linewidth=lw, linestyle=ls, label=resp)
    add_cutoff_markers(ax, freqs, phase_deg, f1, f2, scale, freq_unit, "°")
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Fase Desenrolada (°)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_gd:
    _, time_unit = scale_time_axis(gd_s)
    unit_div = {"ps": 1e-12, "ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0}[time_unit]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    y_peaks = []
    for resp, (f_arr, _, _, g_arr) in curves.items():
        g_scaled = g_arr / unit_div
        lw = 2.4 if resp == response_type else 1.4
        ls = "-" if resp == response_type else "--"
        plot_fn(ax, f_arr / scale, g_scaled, linewidth=lw, linestyle=ls, label=resp)
        valid_g = g_scaled[np.isfinite(g_scaled) & (g_scaled > 0)]
        if valid_g.size > 0:
            y_peaks.append(np.percentile(valid_g, 98))

    add_cutoff_markers(ax, freqs, gd_s / unit_div, f1, f2, scale, freq_unit, time_unit)
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel(f"Atraso de Grupo ({time_unit})")
    if y_peaks:
        ax.set_ylim(0, max(y_peaks) * 1.25)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.divider()

# 5. Exportação para Ansys Circuit (AEDT)
st.subheader("Exportação para Ansys Circuit (AEDT)")
if result["components"]:
    lc_netlist = generate_lc_ansys_circuit_netlist(
        components=result["components"],
        z0=z0,
        r_load=result["r_load"],
        freqs_hz=freqs,
        filter_type=filter_type,
        response_type=response_type,
        order=order,
    )
    file_slug = f"filtro_lc_{filter_type}_{response_type}_{order}ord".lower().replace(" ", "_")
    st.download_button(
        label="Baixar Netlist LC — Ansys Circuit (.cir)",
        data=lc_netlist,
        file_name=f"{file_slug}.cir",
        mime="text/plain",
    )
    st.caption(
        "No Ansys Electronics Desktop: **File → Import → Nexxim Netlist (.cir)** "
        "(já inclui portas `P1`/`P2` e varredura `.LNA`)."
    )
else:
    st.info("A exportação de netlist LC está disponível quando os valores dos componentes L e C são sintetizados.")
