import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from microstrip_engine import (
    SUBSTRATE_PRESETS,
    synthesize_microstrip_lowpass,
    simulate_abcd_response,
    simulate_ideal_lc_lowpass,
    draw_microstrip_layout,
)

st.set_page_config(page_title="Passa-Baixa em Microfita", layout="wide")
st.title("Projeto de Filtro Passa-Baixa em Microfita Planar")
st.caption("Elementos Distribuídos: Impedância em Degraus, Open Stubs e Radial Stubs")

TOPOLOGY_INFO = {
    "Degraus (Stepped-Impedance)": (
        "Alterna seções curtas de linha estreita (alta impedância Z_alta → indutor série) "
        "e linha larga (baixa impedância Z_baixa → capacitor shunt). Fácil de fabricar, porém "
        "apresenta bandas espúrias mais próximas de fc."
    ),
    "Open Stubs (Stubs Abertos)": (
        "Realiza os indutores série com linhas de alta impedância (Z_alta) e os capacitores "
        "shunt com stubs retangulares em circuito aberto de baixa impedância (Z_stub), "
        "dispensando vias de aterramento."
    ),
    "Radial Stubs (Stubs Radiais)": (
        "Substitui os stubs retangulares por setores circulares (ângulo α, raios r_i e r_o). "
        "Reduz efeitos parasitários na junção T e amplia a faixa de rejeição em micro-ondas."
    ),
}

UNIT_FACTORS = {"MHz": 1e6, "GHz": 1e9}

with st.sidebar:
    st.header("1. Topologia Planar")
    topology = st.selectbox("Tipo de Implementação", list(TOPOLOGY_INFO.keys()))
    response_type = st.selectbox("Aproximação", ["Butterworth", "Chebyshev Tipo I", "Bessel"])
    order = st.slider("Ordem do Filtro (N)", min_value=1, max_value=9, value=5)
    first_element = st.radio(
        "Primeiro Elemento",
        ["Série (Indutor)", "Shunt (Capacitor)"],
    )

    ripple_db = 0.5
    if response_type == "Chebyshev Tipo I":
        ripple_db = st.number_input("Ripple na Faixa Passante (dB)", min_value=0.01, max_value=3.0, value=0.5)

    st.divider()
    st.header("2. Frequência e Impedância")
    freq_unit = st.selectbox("Unidade de Frequência", list(UNIT_FACTORS.keys()), index=1)
    scale = UNIT_FACTORS[freq_unit]
    fc_in = st.number_input(f"Frequência de Corte fc ({freq_unit})", min_value=0.01, value=2.4, format="%.3f")
    fc_hz = fc_in * scale
    z0 = st.number_input("Impedância de Referência Z0 (Ω)", min_value=10.0, max_value=200.0, value=50.0)

    st.divider()
    st.header("3. Substrato Dielétrico")
    preset_name = st.selectbox("Substrato", list(SUBSTRATE_PRESETS.keys()), index=1)
    preset = SUBSTRATE_PRESETS[preset_name]
    er = st.number_input("Constante Dielétrica (εr)", min_value=1.05, max_value=25.0, value=float(preset["er"]), format="%.3f")
    h_mm = st.number_input("Espessura do Substrato h (mm)", min_value=0.05, max_value=10.0, value=float(preset["h_mm"]), format="%.3f")

    st.divider()
    st.header("4. Parâmetros das Linhas")
    z_high = st.number_input("Impedância Alta Z_alta (Ω) [Indutor]", min_value=z0 + 5.0, max_value=200.0, value=120.0)

    z_low = 20.0
    radial_angle_deg = 60.0
    radial_ri_mm = 0.5

    if topology in ("Degraus (Stepped-Impedance)", "Open Stubs (Stubs Abertos)"):
        label_zl = "Impedância Baixa Z_baixa (Ω) [Capacitor]" if topology.startswith("Degraus") else "Impedância do Open Stub Z_s (Ω)"
        z_low = st.number_input(label_zl, min_value=5.0, max_value=z0 - 5.0, value=20.0)
    else:
        radial_angle_deg = st.slider("Ângulo do Radial Stub α (°)", min_value=30.0, max_value=120.0, value=60.0, step=5.0)
        radial_ri_mm = st.number_input("Raio Interno r_i (mm)", min_value=0.1, max_value=3.0, value=0.5, format="%.2f")

# Descrição da topologia
st.info(f"**{topology}:** {TOPOLOGY_INFO[topology]}")

# Síntese física
design = synthesize_microstrip_lowpass(
    topology=topology,
    response_type=response_type,
    order=order,
    fc_hz=fc_hz,
    z0=z0,
    er=er,
    h_mm=h_mm,
    z_high=z_high,
    z_low=z_low,
    ripple_db=ripple_db,
    first_element=first_element,
    radial_angle_deg=radial_angle_deg,
    radial_ri_mm=radial_ri_mm,
)

for warn in design["warnings"]:
    st.warning(warn)

# Resumo das linhas de referência
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Linha {z0:.0f} Ω (W0)", f"{design['line_z0']['w_mm']:.3f} mm", f"ε_eff = {design['line_z0']['er_eff']:.3f}")
c2.metric(f"Linha Alta {z_high:.0f} Ω (Wh)", f"{design['line_zh']['w_mm']:.3f} mm", f"ε_eff = {design['line_zh']['er_eff']:.3f}")
if topology != "Radial Stubs (Stubs Radiais)":
    c3.metric(f"Linha Baixa {z_low:.0f} Ω (Wl)", f"{design['line_zl']['w_mm']:.3f} mm", f"ε_eff = {design['line_zl']['er_eff']:.3f}")
else:
    c3.metric("Radial Stub", f"α = {radial_angle_deg:.0f}°", f"r_i = {radial_ri_mm:.2f} mm")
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
if topology == "Radial Stubs (Stubs Radiais)":
    cols = ["Estágio", "Elemento", "g_k", "Zc (Ω)", "ε_eff", "W (mm)", "L (mm)", "r_i (mm)", "r_o (mm)", "α (°)"]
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
f_max_mult = st.slider(
    "Frequência Máxima de Simulação (múltiplo de fc — permite visualizar bandas espúrias)",
    min_value=1.5,
    max_value=6.0,
    value=3.5,
    step=0.5,
)
show_ideal = st.checkbox("Sobrepor curva do protótipo LC ideal", value=True)

freqs_hz = np.linspace(max(fc_hz * 0.02, 1e6), fc_hz * f_max_mult, 1200)
s21_db, s11_db, phase_deg = simulate_abcd_response(design, freqs_hz, z0)
ideal_db = simulate_ideal_lc_lowpass(response_type, order, fc_hz, freqs_hz, ripple_db)

tab_s, tab_phase = st.tabs(["Parâmetros S (|S21| e |S11|)", "Fase de S21 (°)"])

with tab_s:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(freqs_hz / scale, s21_db, linewidth=2.2, label="|S21| Microfita (dB)")
    ax.plot(freqs_hz / scale, s11_db, linewidth=1.6, linestyle="--", label="|S11| Retorno (dB)")
    if show_ideal:
        ax.plot(freqs_hz / scale, ideal_db, linewidth=1.4, linestyle=":", color="black", label="|S21| Protótipo LC Ideal")

    s21_fc = float(np.interp(fc_hz, freqs_hz, s21_db))
    ax.axvline(fc_in, color="dimgray", linestyle="--", linewidth=1.0)
    ax.axhline(-3.0, color="red", linestyle=":", linewidth=1.0, label="-3 dB")
    ax.plot(fc_in, s21_fc, marker="o", color="crimson", markersize=7, zorder=5)
    ax.annotate(
        f"fc = {fc_in:.3g} {freq_unit}\n|S21| = {s21_fc:.2f} dB",
        xy=(fc_in, s21_fc),
        xytext=(8, -22),
        textcoords="offset points",
        fontsize=8.5,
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
    ax.axvline(fc_in, color="dimgray", linestyle="--", linewidth=1.0, label=f"fc = {fc_in:.3g} {freq_unit}")
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Fase Desenrolada (°)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.divider()

# 4. Equações Utilizadas no Projeto
st.subheader("Equações Utilizadas no Projeto")

st.markdown("**1. Síntese da Linha de Microfita (Largura $W$, $\\varepsilon_{\\text{eff}}$ e $\\lambda_g$)**")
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
    r"\lambda_g = \frac{c}{f_c \sqrt{\varepsilon_{\text{eff}}}}, \qquad "
    r"\beta(f) = \frac{2\pi f \sqrt{\varepsilon_{\text{eff}}}}{c}"
)

st.markdown("**2. Síntese dos Elementos do Filtro Passa-Baixa a partir de $g_k$**")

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
    st.markdown("* **Seções Capacitivas Shunt (Open Stub de impedância $Z_s$):**")
    st.latex(
        r"B_{\text{stub}}(f_c) = \frac{1}{Z_s}\tan(\theta_s) = \frac{g_k}{Z_0} \implies "
        r"\theta_s = \arctan\!\left(\frac{g_k Z_s}{Z_0}\right), \qquad "
        r"l_s = \frac{\theta_s \lambda_{g,s}}{2\pi}"
    )

else:
    st.markdown("* **Seções Indutivas Série (linha de alta impedância $Z_{\\text{alta}}$):**")
    st.latex(
        r"\theta_L = \beta_h l_L = \frac{g_k Z_0}{Z_{\text{alta}}} \quad (\text{rad}), \qquad "
        r"l_L = \frac{\theta_L \lambda_{g,h}}{2\pi}"
    )
    st.markdown("* **Seções Capacitivas Shunt (Radial Stub de ângulo $\\alpha$, raio interno $r_i$ e raio externo $r_o$):**")
    st.latex(
        r"Z_{\text{in,rad}}(f) = j \frac{\eta_0 h}{\alpha r_i \sqrt{\varepsilon_{\text{eff}}}} \cdot "
        r"\frac{J_0(k r_i) Y_1(k r_o) - Y_0(k r_i) J_1(k r_o)}{J_1(k r_i) Y_1(k r_o) - Y_1(k r_i) J_1(k r_o)}, \qquad "
        r"k = \frac{2\pi f \sqrt{\varepsilon_{\text{eff}}}}{c}"
    )
    st.latex(
        r"\text{Im}\!\left\{\frac{1}{Z_{\text{in,rad}}(f_c, r_o)}\right\} = \frac{g_k}{Z_0} \implies \text{resolve-se numericamente para } r_o"
    )

st.markdown("**3. Análise em Frequência (Matriz ABCD em Cascata e Parâmetros $S$)**")
st.latex(
    r"\mathbf{T}_{\text{linha}} = \begin{bmatrix} \cos(\beta l) & j Z_c \sin(\beta l) \\ j Y_c \sin(\beta l) & \cos(\beta l) \end{bmatrix}, \qquad "
    r"\mathbf{T}_{\text{stub}} = \begin{bmatrix} 1 & 0 \\ Y_{\text{stub}}(f) & 1 \end{bmatrix}, \qquad "
    r"\begin{bmatrix} A & B \\ C & D \end{bmatrix} = \prod_{i=1}^{N} \mathbf{T}_i"
)
st.latex(
    r"S_{21}(f) = \frac{2\sqrt{Z_0 R_L}}{A R_L + B + C Z_0 R_L + D Z_0}, \qquad "
    r"S_{11}(f) = \frac{A R_L + B - C Z_0 R_L - D Z_0}{A R_L + B + C Z_0 R_L + D Z_0}"
)
