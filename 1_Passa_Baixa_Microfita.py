import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from microstrip_engine import (
    SUBSTRATE_PRESETS,
    synthesize_microstrip_filter,
    simulate_abcd_response,
    simulate_ideal_lc_filter,
    draw_microstrip_layout,
)

st.set_page_config(page_title="Filtros em Microfita", layout="wide")
st.title("Projeto de Filtros em Microfita Planar")
st.caption("Elementos Distribuídos: Passa-Baixa (Degraus e Open Stubs) e Passa-Faixa (Linhas Acopladas Paralelas)")

TOPOLOGY_INFO = {
    "Degraus (Stepped-Impedance)": (
        "Filtro Passa-Baixa que alterna seções curtas de linha estreita (alta impedância Z_alta → indutor série) "
        "e linha larga (baixa impedância Z_baixa → capacitor shunt). Fácil de fabricar, porém apresenta bandas espúrias mais próximas de fc."
    ),
    "Open Stubs (Stubs Abertos)": (
        "Filtro Passa-Baixa que realiza os indutores série com linhas de alta impedância (Z_alta) e os capacitores "
        "shunt com stubs retangulares em circuito aberto de baixa impedância (Z_baixa), dispensando vias de aterramento."
    ),
    "Linhas Acopladas (Edge-Coupled)": (
        "Filtro Passa-Faixa composto por N+1 seções de linhas acopladas paralelas de comprimento λg/4 em f0. "
        "Cada seção atua como um inversor de admitância J definido pelas impedâncias de modo par (Z0e) e modo ímpar (Z0o)."
    ),
}

UNIT_FACTORS = {"MHz": 1e6, "GHz": 1e9}

if "sub_er" not in st.session_state:
    st.session_state["sub_er"] = 3.55
if "sub_h_mm" not in st.session_state:
    st.session_state["sub_h_mm"] = 0.813


def apply_substrate_preset():
    sel = st.session_state["sub_preset"]
    if sel != "Personalizado":
        st.session_state["sub_er"] = float(SUBSTRATE_PRESETS[sel]["er"])
        st.session_state["sub_h_mm"] = float(SUBSTRATE_PRESETS[sel]["h_mm"])


with st.sidebar:
    st.header("1. Topologia Planar")
    topology = st.selectbox("Tipo de Implementação", list(TOPOLOGY_INFO.keys()))
    is_coupled = topology == "Linhas Acopladas (Edge-Coupled)"

    response_type = st.selectbox("Aproximação", ["Butterworth", "Chebyshev Tipo I", "Bessel"])
    order = st.slider("Ordem do Filtro (N)", min_value=1, max_value=9, value=3 if is_coupled else 5)

    first_element = "Série (Indutor)"
    if not is_coupled:
        first_element = st.radio("Primeiro Elemento", ["Série (Indutor)", "Shunt (Capacitor)"])

    ripple_db = 0.5
    if response_type == "Chebyshev Tipo I":
        ripple_db = st.number_input("Ripple na Faixa Passante (dB)", min_value=0.01, max_value=3.0, value=0.5)

    st.divider()
    st.header("2. Frequência e Impedância")
    freq_unit = st.selectbox("Unidade de Frequência", list(UNIT_FACTORS.keys()), index=1)
    scale = UNIT_FACTORS[freq_unit]

    fc_in = None
    f1_in = None
    f2_in = None
    if is_coupled:
        f1_in = st.number_input(f"Frequência Inferior f1 ({freq_unit})", min_value=0.01, value=2.30, format="%.3f")
        f2_in = st.number_input(f"Frequência Superior f2 ({freq_unit})", min_value=f1_in + 0.01, value=2.50, format="%.3f")
        fc_hz, f1_hz, f2_hz = None, f1_in * scale, f2_in * scale
    else:
        fc_in = st.number_input(f"Frequência de Corte fc ({freq_unit})", min_value=0.01, value=2.40, format="%.3f")
        fc_hz, f1_hz, f2_hz = fc_in * scale, None, None

    z0 = st.number_input("Impedância de Referência Z0 (Ω)", min_value=10.0, max_value=200.0, value=50.0)

    st.divider()
    st.header("3. Substrato Dielétrico")
    st.selectbox(
        "Preset de Substrato (ou ajuste livremente abaixo)",
        list(SUBSTRATE_PRESETS.keys()),
        index=1,
        key="sub_preset",
        on_change=apply_substrate_preset,
    )
    er = st.number_input(
        "Permissividade Relativa (εr)",
        min_value=1.05,
        max_value=30.0,
        step=0.05,
        format="%.3f",
        key="sub_er",
    )
    h_unit = st.radio("Unidade da Altura (h)", ["mm", "mils"], horizontal=True)
    if h_unit == "mm":
        h_mm = st.number_input(
            "Altura do Substrato h (mm)",
            min_value=0.05,
            max_value=10.0,
            step=0.05,
            format="%.3f",
            key="sub_h_mm",
        )
    else:
        h_mils = st.number_input(
            "Altura do Substrato h (mils)",
            min_value=2.0,
            max_value=400.0,
            value=float(st.session_state["sub_h_mm"] / 0.0254),
            step=1.0,
            format="%.1f",
        )
        h_mm = h_mils * 0.0254
        st.session_state["sub_h_mm"] = h_mm

    z_high = 120.0
    z_low = 20.0
    if not is_coupled:
        st.divider()
        st.header("4. Impedâncias das Linhas")
        z_high = st.number_input(
            "Impedância Alta Z_alta (Ω) [Indutor Série]",
            min_value=float(z0 + 1.0),
            max_value=250.0,
            value=max(120.0, float(z0 + 10.0)),
            step=5.0,
        )
        z_low = st.number_input(
            "Impedância Baixa Z_baixa (Ω) [Degrau / Open Stub]",
            min_value=5.0,
            max_value=float(z0 - 1.0),
            value=min(20.0, float(z0 - 10.0)),
            step=2.0,
        )

st.info(f"**{topology}:** {TOPOLOGY_INFO[topology]}")
st.caption(f"Substrato ativo: εr = {er:.3f} | Altura h = {h_mm:.3f} mm ({h_mm / 0.0254:.1f} mils)")

design = synthesize_microstrip_filter(
    topology=topology,
    response_type=response_type,
    order=order,
    z0=z0,
    er=er,
    h_mm=h_mm,
    fc_hz=fc_hz,
    f1_hz=f1_hz,
    f2_hz=f2_hz,
    z_high=z_high,
    z_low=z_low,
    ripple_db=ripple_db,
    first_element=first_element,
)

for warn in design["warnings"]:
    st.warning(warn)

# Resumo superior
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Linha {z0:.0f} Ω (W0)", f"{design['line_z0']['w_mm']:.3f} mm", f"ε_eff = {design['line_z0']['er_eff']:.3f}")
if is_coupled:
    f0_disp = design["f0_hz"] / scale
    c2.metric("Frequência Central f0", f"{f0_disp:.3f} {freq_unit}", f"BW = {f2_in - f1_in:.3f} {freq_unit}")
    c3.metric("Banda Fracionária (FBW)", f"{design['fbw'] * 100:.2f} %", f"{order + 1} seções acopladas")
    c4.metric("Terminação (RL)", f"{design['r_load']:.2f} Ω", "Casada em Z0")
else:
    c2.metric(f"Linha Alta {z_high:.0f} Ω (Wh)", f"{design['line_zh']['w_mm']:.3f} mm", f"ε_eff = {design['line_zh']['er_eff']:.3f}")
    c3.metric(f"Linha Baixa {z_low:.0f} Ω (Wl)", f"{design['line_zl']['w_mm']:.3f} mm", f"ε_eff = {design['line_zl']['er_eff']:.3f}")
    c4.metric("Carga (RL)", f"{design['r_load']:.2f} Ω", f"fc = {fc_in:.3g} {freq_unit}")

st.divider()

# 1. Layout 2D Planar
st.subheader("Layout 2D em Microfita (Escala Real em mm)")
layout_fig = draw_microstrip_layout(design)
st.pyplot(layout_fig, use_container_width=True)
plt.close(layout_fig)

st.divider()

# 2. Tabela de Dimensões Físicas
st.subheader("Dimensões Físicas Calculadas")
df = pd.DataFrame(design["sections"])
if is_coupled:
    cols = ["Seção", "Z0·J", "Z0e (Ω)", "Z0o (Ω)", "ε_eff,e", "ε_eff,o", "W (mm)", "S (mm)", "L (mm)"]
else:
    cols = ["Estágio", "Elemento", "g_k", "Zc (Ω)", "ε_eff", "θ (°)", "W (mm)", "L (mm)"]

st.dataframe(
    df[cols].style.format(precision=3, na_rep="—"),
    use_container_width=True,
    hide_index=True,
)

st.divider()

# 3. Análise em Frequência (Parâmetros S via Matriz ABCD)
st.subheader(f"Resposta em Frequência via Matriz ABCD ({freq_unit})")
if is_coupled:
    f_span_mult = st.slider(
        "Janela de Frequência em torno de f0 (permite visualizar harmônica em 3·f0)",
        min_value=1.5,
        max_value=4.0,
        value=2.0,
        step=0.25,
    )
    f0_hz = design["f0_hz"]
    freqs_hz = np.linspace(max(f0_hz * 0.2, 1e6), f0_hz * f_span_mult, 1400)
else:
    f_max_mult = st.slider(
        "Frequência Máxima de Simulação (múltiplo de fc — permite visualizar bandas espúrias)",
        min_value=1.5,
        max_value=6.0,
        value=3.5,
        step=0.5,
    )
    freqs_hz = np.linspace(max(fc_hz * 0.02, 1e6), fc_hz * f_max_mult, 1200)

show_ideal = st.checkbox("Sobrepor curva do protótipo LC ideal", value=True)

s21_db, s11_db, phase_deg = simulate_abcd_response(design, freqs_hz, z0)
ideal_db = simulate_ideal_lc_filter(
    design["filter_class"], response_type, order, freqs_hz, fc_hz, f1_hz, f2_hz, ripple_db
)

tab_s, tab_phase = st.tabs(["Parâmetros S (|S21| e |S11|)", "Fase de S21 (°)"])

with tab_s:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(freqs_hz / scale, s21_db, linewidth=2.2, label="|S21| Microfita (dB)")
    ax.plot(freqs_hz / scale, s11_db, linewidth=1.6, linestyle="--", label="|S11| Retorno (dB)")
    if show_ideal:
        ax.plot(freqs_hz / scale, ideal_db, linewidth=1.4, linestyle=":", color="black", label="|S21| Protótipo LC Ideal")

    ax.axhline(-3.0, color="red", linestyle=":", linewidth=1.0, label="-3 dB")
    markers = [("f1", f1_hz), ("f2", f2_hz)] if is_coupled else [("fc", fc_hz)]
    for lbl, f_mark in markers:
        if freqs_hz[0] <= f_mark <= freqs_hz[-1]:
            y_mark = float(np.interp(f_mark, freqs_hz, s21_db))
            ax.axvline(f_mark / scale, color="dimgray", linestyle="--", linewidth=1.0)
            ax.plot(f_mark / scale, y_mark, marker="o", color="crimson", markersize=7, zorder=5)
            ax.annotate(
                f"{lbl} = {f_mark / scale:.3g} {freq_unit}\n|S21| = {y_mark:.2f} dB",
                xy=(f_mark / scale, y_mark),
                xytext=(8, -22),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color="crimson",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="crimson", alpha=0.85),
            )

    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-60, 3)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_phase:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(freqs_hz / scale, phase_deg, linewidth=2.0, label="Fase ∠S21 (°)")
    for lbl, f_mark in markers:
        ax.axvline(f_mark / scale, color="dimgray", linestyle="--", linewidth=1.0, label=f"{lbl} = {f_mark / scale:.3g} {freq_unit}")
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Fase Desenrolada (°)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.divider()

# 4. Equações Utilizadas no Projeto
st.subheader("Equações Utilizadas no Projeto")

st.markdown("**1. Síntese da Linha de Microfita Simples (Largura $W$, $\\varepsilon_{\\text{eff}}$ e $\\lambda_g$)**")
st.latex(
    r"A = \frac{Z_c}{60}\sqrt{\frac{\varepsilon_r + 1}{2}} + \frac{\varepsilon_r - 1}{\varepsilon_r + 1}\left(0.23 + \frac{0.11}{\varepsilon_r}\right), \qquad "
    r"B = \frac{377\pi}{2 Z_c \sqrt{\varepsilon_r}}"
)
st.latex(
    r"\frac{W}{h} = \begin{cases} "
    r"\dfrac{8 e^{A}}{e^{2A} - 2}, & \text{se } \dfrac{W}{h} < 2 \\[10pt]"
    r"\dfrac{2}{\pi}\left[B - 1 - \ln(2B - 1) + \dfrac{\varepsilon_r - 1}{2\varepsilon_r}\left(\ln(B - 1) + 0.39 - \dfrac{0.61}{\varepsilon_r}\right)\right], & \text{se } \dfrac{W}{h} \ge 2"
    r"\end{cases}"
)
st.latex(
    r"\varepsilon_{\text{eff}} = \frac{\varepsilon_r + 1}{2} + \frac{\varepsilon_r - 1}{2}\frac{1}{\sqrt{1 + 12\frac{h}{W}}}, \qquad "
    r"\lambda_g = \frac{c}{f \sqrt{\varepsilon_{\text{eff}}}}, \qquad "
    r"\beta(f) = \frac{2\pi f \sqrt{\varepsilon_{\text{eff}}}}{c}"
)

st.markdown("**2. Síntese dos Elementos a partir do Protótipo $g_k$**")

if topology == "Degraus (Stepped-Impedance)":
    st.markdown("* **Seções Indutivas (linha estreita de impedância $Z_{\\text{alta}}$):**")
    st.latex(
        r"\theta_L = \beta_h l_L = \frac{g_k Z_0}{Z_{\text{alta}}} \quad (\text{rad}), \qquad "
        r"l_L = \frac{\theta_L \lambda_{g,h}}{2\pi}"
    )
    st.markdown("* **Seções Capacitivas (linha larga de impedância $Z_{\\text{baixa}}$):**")
    st.latex(
        r"\theta_C = \beta_l l_C = \frac{g_k Z_{\text{baixa}}}{Z_0} \quad (\text{rad}), \qquad "
        r"l_C = \frac{\theta_C \lambda_{g,l}}{2\pi}"
    )

elif topology == "Open Stubs (Stubs Abertos)":
    st.markdown("* **Seções Indutivas Série (linha de alta impedância $Z_{\\text{alta}}$):**")
    st.latex(
        r"\theta_L = \beta_h l_L = \frac{g_k Z_0}{Z_{\text{alta}}} \quad (\text{rad}), \qquad "
        r"l_L = \frac{\theta_L \lambda_{g,h}}{2\pi}"
    )
    st.markdown("* **Seções Capacitivas Shunt (Open Stub de impedância $Z_{\\text{baixa}}$):**")
    st.latex(
        r"B_{\text{stub}}(f_c) = \frac{1}{Z_{\text{baixa}}}\tan(\theta_s) = \frac{g_k}{Z_0} \implies "
        r"\theta_s = \arctan\!\left(\frac{g_k Z_{\text{baixa}}}{Z_0}\right), \qquad "
        r"l_s = \frac{\theta_s \lambda_{g,l}}{2\pi}"
    )

else:
    st.markdown("* **Inversores de Admitância ($J_{k,k+1}$) e Impedâncias de Modo Par ($Z_{0e}$) e Ímpar ($Z_{0o}$):**")
    st.latex(
        r"f_0 = \sqrt{f_1 f_2}, \qquad \Delta = \frac{f_2 - f_1}{f_0}"
    )
    st.latex(
        r"Z_0 J_{01} = \sqrt{\frac{\pi \Delta}{2 g_1}}, \qquad "
        r"Z_0 J_{k,k+1} = \frac{\pi \Delta}{2\sqrt{g_k g_{k+1}}}, \qquad "
        r"Z_0 J_{N,N+1} = \sqrt{\frac{\pi \Delta}{2 g_N g_{N+1}}}"
    )
    st.latex(
        r"Z_{0e} = Z_0\left[1 + Z_0 J + (Z_0 J)^2\right], \qquad "
        r"Z_{0o} = Z_0\left[1 - Z_0 J + (Z_0 J)^2\right]"
    )
    st.markdown("* **Síntese Física de $W/h$ e $S/h$ (Akhtarzad) e Comprimento $\\lambda_g/4$:**")
    st.latex(
        r"Z_{0se} = \frac{Z_{0e}}{2} \to \left(\frac{W}{h}\right)_{se}, \qquad "
        r"Z_{0so} = \frac{Z_{0o}}{2} \to \left(\frac{W}{h}\right)_{so}"
    )
    st.latex(
        r"g' = \cosh\!\left(\frac{\pi S}{2 h}\right), \qquad "
        r"h' = \cosh\!\left(\pi\frac{W}{h} + \frac{\pi S}{2 h}\right), \qquad "
        r"L = \frac{c}{4 f_0 \sqrt{\varepsilon_{\text{eff,m}}}}"
    )

st.markdown("**3. Análise em Frequência (Matriz ABCD em Cascata e Parâmetros $S$)**")
if is_coupled:
    st.latex(
        r"Z_{11} = Z_{22} = -\frac{j}{2}\left(Z_{0e}\cot\theta_e + Z_{0o}\cot\theta_o\right), \qquad "
        r"Z_{12} = Z_{21} = -\frac{j}{2}\left(Z_{0e}\csc\theta_e - Z_{0o}\csc\theta_o\right)"
    )
    st.latex(
        r"\mathbf{T}_{\text{acoplada}} = \begin{bmatrix} Z_{11}/Z_{21} & (Z_{11}^2 - Z_{21}^2)/Z_{21} \\ 1/Z_{21} & Z_{11}/Z_{21} \end{bmatrix}, \qquad "
        r"\begin{bmatrix} A & B \\ C & D \end{bmatrix} = \prod_{i=1}^{N+1} \mathbf{T}_i"
    )
else:
    st.latex(
        r"\mathbf{T}_{\text{linha}} = \begin{bmatrix} \cos(\beta l) & j Z_c \sin(\beta l) \\ j Y_c \sin(\beta l) & \cos(\beta l) \end{bmatrix}, \qquad "
        r"\mathbf{T}_{\text{stub}} = \begin{bmatrix} 1 & 0 \\ Y_{\text{stub}}(f) & 1 \end{bmatrix}, \qquad "
        r"\begin{bmatrix} A & B \\ C & D \end{bmatrix} = \prod_{i=1}^{N} \mathbf{T}_i"
    )

st.latex(
    r"S_{21}(f) = \frac{2\sqrt{Z_0 R_L}}{A R_L + B + C Z_0 R_L + D Z_0}, \qquad "
    r"S_{11}(f) = \frac{A R_L + B - C Z_0 R_L - D Z_0}{A R_L + B + C Z_0 R_L + D Z_0}"
)
