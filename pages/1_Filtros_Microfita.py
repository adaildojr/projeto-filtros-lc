import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from microstrip_engine import (
    SUBSTRATE_PRESETS,
    FILTER_CATALOG,
    synthesize_microstrip_filter,
    simulate_abcd_response,
    simulate_ideal_lc_filter,
    draw_microstrip_layout,
)
from ansys_export import (
    generate_hfss_script,
    generate_ansys_circuit_netlist,
    generate_touchstone_s2p,
    generate_dxf_layout,
)

st.set_page_config(page_title="Filtros em Microfita Planar", layout="wide")
st.title("Projeto de Filtros em Microfita Planar (Elementos Distribuídos)")
st.caption("Passa-Baixa, Passa-Alta, Passa-Faixa e Rejeita-Faixa com Síntese Física, Layout 2D, Matriz ABCD, Equações e Exportação Ansys/DXF")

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
    st.header("1. Tipo e Estrutura Planar")
    filter_type = st.selectbox("Tipo de Filtro", list(FILTER_CATALOG.keys()))
    structure = st.selectbox("Estrutura Recomendada", FILTER_CATALOG[filter_type]["structures"])
    response_type = st.selectbox("Aproximação", ["Butterworth", "Chebyshev Tipo I", "Bessel"])
    order = st.slider("Ordem do Filtro (N)", min_value=1, max_value=9, value=3 if "Faixa" in filter_type else 5)

    first_element = "Série"
    if filter_type == "Passa-Baixa (Low-Pass)" or structure == "Terra Defeituoso (DGS)":
        first_element = st.radio("Primeiro Elemento", ["Série", "Shunt"])

    radial_mode = "Butterfly (Duplo Simétrico)"
    radial_angle_deg = 60.0
    radial_ri_mm = 0.5
    if structure == "Tocos Radiais (Radial / Butterfly Stubs)":
        radial_mode = st.radio("Tipo de Toco Radial", ["Butterfly (Duplo Simétrico)", "Simples (1 asa)"])
        radial_angle_deg = st.slider("Ângulo do Setor α (°)", 30.0, 120.0, 60.0, 5.0)
        radial_ri_mm = st.number_input("Raio Interno r_i (mm)", 0.1, 3.0, 0.5, format="%.2f")

    bp_via_mode = "Interdigital (λ/4)"
    if structure == "Interdigital e Combline":
        bp_via_mode = st.radio("Topologia com Vias", ["Interdigital (λ/4)", "Combline (λ/8 + C)"])

    notch_mode = "Spurline (Fenda na Trilha)"
    if structure == "Ressoadores em Anel Aberto (Split-Ring / Spurline)":
        notch_mode = st.radio("Geometria do Ressoador", ["Spurline (Fenda na Trilha)", "Anel Aberto (Split-Ring)"])

    ripple_db = 0.5
    if response_type == "Chebyshev Tipo I":
        ripple_db = st.number_input("Ripple na Faixa Passante (dB)", 0.01, 3.0, 0.5)

    st.divider()
    st.header("2. Frequência e Impedância")
    freq_unit = st.selectbox("Unidade de Frequência", list(UNIT_FACTORS.keys()), index=1)
    scale = UNIT_FACTORS[freq_unit]

    is_band = filter_type in ("Passa-Faixa (Band-Pass)", "Rejeita-Faixa (Band-Stop / Notch)")
    fc_in = f1_in = f2_in = None
    if is_band:
        f1_in = st.number_input(f"Frequência Inferior f1 ({freq_unit})", min_value=0.01, value=2.30, format="%.3f")
        f2_in = st.number_input(f"Frequência Superior f2 ({freq_unit})", min_value=f1_in + 0.01, value=2.50, format="%.3f")
        fc_hz, f1_hz, f2_hz = None, f1_in * scale, f2_in * scale
    else:
        fc_in = st.number_input(f"Frequência de Corte fc ({freq_unit})", min_value=0.01, value=2.40, format="%.3f")
        fc_hz, f1_hz, f2_hz = fc_in * scale, None, None

    z0 = st.number_input("Impedância de Referência Z0 (Ω)", 10.0, 200.0, 50.0)

    st.divider()
    st.header("3. Substrato Dielétrico")
    st.selectbox(
        "Preset de Substrato", list(SUBSTRATE_PRESETS.keys()), index=1,
        key="sub_preset", on_change=apply_substrate_preset,
    )
    er = st.number_input("Permissividade Relativa (εr)", 1.05, 30.0, step=0.05, format="%.3f", key="sub_er")
    h_unit = st.radio("Unidade da Altura (h)", ["mm", "mils"], horizontal=True)
    if h_unit == "mm":
        h_mm = st.number_input("Altura do Substrato h (mm)", 0.05, 10.0, step=0.05, format="%.3f", key="sub_h_mm")
    else:
        h_mils = st.number_input("Altura h (mils)", 2.0, 400.0, float(st.session_state["sub_h_mm"] / 0.0254), step=1.0, format="%.1f")
        h_mm = h_mils * 0.0254
        st.session_state["sub_h_mm"] = h_mm

    z_high, z_low = 120.0, 20.0
    if filter_type == "Passa-Baixa (Low-Pass)":
        st.divider()
        st.header("4. Impedâncias das Linhas")
        z_high = st.number_input("Impedância Alta Z_alta (Ω)", float(z0 + 1.0), 250.0, max(120.0, float(z0 + 10.0)), step=5.0)
        z_low = st.number_input("Impedância Baixa Z_baixa (Ω)", 5.0, float(z0 - 1.0), min(20.0, float(z0 - 10.0)), step=2.0)

# Explicação do tipo de filtro
info = FILTER_CATALOG[filter_type]
col_i1, col_i2 = st.columns(2)
col_i1.info(f"**Comportamento Físico Principal ({filter_type}):**\n\n{info['behavior']}")
col_i2.success(f"**Vantagens e Aplicações Típicas:**\n\n{info['advantages']}")
st.caption(f"Substrato ativo: εr = {er:.3f} | Altura h = {h_mm:.3f} mm ({h_mm / 0.0254:.1f} mils) | Estrutura: **{structure}**")

# Síntese física
design = synthesize_microstrip_filter(
    filter_type=filter_type, structure=structure, response_type=response_type,
    order=order, z0=z0, er=er, h_mm=h_mm, fc_hz=fc_hz, f1_hz=f1_hz, f2_hz=f2_hz,
    z_high=z_high, z_low=z_low, ripple_db=ripple_db, first_element=first_element,
    radial_mode=radial_mode, radial_angle_deg=radial_angle_deg, radial_ri_mm=radial_ri_mm,
    bp_via_mode=bp_via_mode, notch_mode=notch_mode,
)

for w_msg in design["warnings"]:
    st.warning(w_msg)

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Linha {z0:.0f} Ω (W0)", f"{design['line_z0']['w_mm']:.3f} mm", f"ε_eff = {design['line_z0']['er_eff']:.3f}")
if is_band:
    m2.metric("Frequência Central f0", f"{design['f0_hz'] / scale:.3f} {freq_unit}", f"BW = {f2_in - f1_in:.3f} {freq_unit}")
    m3.metric("Banda Fracionária (FBW)", f"{design['fbw'] * 100:.2f} %", f"Ordem N = {order}")
else:
    m2.metric("Frequência de Corte fc", f"{fc_in:.3f} {freq_unit}", f"Ordem N = {order}")
    m3.metric("Largura Z_alta / Z_baixa", f"{design['line_zh']['w_mm']:.2f} / {design['line_zl']['w_mm']:.2f} mm", "Referência planar")
m4.metric("Carga (RL)", f"{design['r_load']:.2f} Ω", f"Fonte Rs = {z0:.1f} Ω")

st.divider()

# 1. Layout 2D Planar
st.subheader("Layout Planar 2D em Microfita (Escala Real em mm)")
fig_lay = draw_microstrip_layout(design)
st.pyplot(fig_lay, use_container_width=True)
plt.close(fig_lay)

st.divider()

# 2. Tabela de Dimensões
st.subheader("Dimensões Físicas Calculadas")
df = pd.DataFrame(design["sections"]).drop(columns=["kind"], errors="ignore")
st.dataframe(df.style.format(precision=3, na_rep="—"), use_container_width=True, hide_index=True)

st.divider()

# 3. Resposta em Frequência (Matriz ABCD)
st.subheader(f"Resposta em Frequência via Matriz ABCD ({freq_unit})")
f_mult = st.slider("Faixa de Frequência de Simulação (múltiplo de fc ou f0)", 1.5, 5.0, 3.0 if not is_band else 2.0, 0.25)
show_ideal = st.checkbox("Sobrepor curva do protótipo LC ideal", value=True)

f_ref = design["f0_hz"] if is_band else fc_hz
freqs_hz = np.linspace(max(f_ref * 0.05, 1e6), f_ref * f_mult, 1400)
s21_db, s11_db, phase_deg = simulate_abcd_response(design, freqs_hz, z0)
ideal_db = simulate_ideal_lc_filter(
    design["filter_class"], response_type, order, freqs_hz, fc_hz, f1_hz, f2_hz, ripple_db
)

tab_s, tab_p = st.tabs(["Parâmetros S (|S21| e |S11|)", "Fase de S21 (°)"])
markers = [("f1", f1_hz), ("f2", f2_hz)] if is_band else [("fc", fc_hz)]

with tab_s:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(freqs_hz / scale, s21_db, lw=2.2, label="|S21| Microfita (dB)")
    ax.plot(freqs_hz / scale, s11_db, lw=1.5, ls="--", label="|S11| Retorno (dB)")
    if show_ideal:
        ax.plot(freqs_hz / scale, ideal_db, lw=1.3, ls=":", color="black", label="|S21| Protótipo LC Ideal")
    ax.axhline(-3.0, color="red", ls=":", lw=1.0, label="-3 dB")
    for lbl, fm in markers:
        if freqs_hz[0] <= fm <= freqs_hz[-1]:
            ym = float(np.interp(fm, freqs_hz, s21_db))
            ax.axvline(fm / scale, color="dimgray", ls="--", lw=1.0)
            ax.plot(fm / scale, ym, "o", color="crimson", ms=7, zorder=5)
            ax.annotate(
                f"{lbl} = {fm / scale:.3g} {freq_unit}\n|S21| = {ym:.2f} dB",
                xy=(fm / scale, ym), xytext=(8, -22), textcoords="offset points",
                fontsize=8.2, fontweight="bold", color="crimson",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="crimson", alpha=0.85),
            )
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-60, 3)
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_p:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(freqs_hz / scale, phase_deg, lw=2.0, label="Fase ∠S21 (°)")
    for lbl, fm in markers:
        ax.axvline(fm / scale, color="dimgray", ls="--", lw=1.0, label=f"{lbl} = {fm / scale:.3g} {freq_unit}")
    ax.set_xlabel(f"Frequência ({freq_unit})")
    ax.set_ylabel("Fase Desenrolada (°)")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.divider()

# 4. Equações Utilizadas
st.subheader("Equações Utilizadas no Projeto")

st.markdown("**1. Síntese da Linha de Microfita Simples ($W/h$, $\\varepsilon_{\\text{eff}}$ e $\\lambda_g$)**")
st.latex(
    r"A = \frac{Z_c}{60}\sqrt{\frac{\varepsilon_r + 1}{2}} + \frac{\varepsilon_r - 1}{\varepsilon_r + 1}\left(0.23 + \frac{0.11}{\varepsilon_r}\right), \qquad "
    r"B = \frac{377\pi}{2 Z_c \sqrt{\varepsilon_r}}"
)
st.latex(
    r"\varepsilon_{\text{eff}} = \frac{\varepsilon_r + 1}{2} + \frac{\varepsilon_r - 1}{2}\frac{1}{\sqrt{1 + 12\frac{h}{W}}}, \qquad "
    r"\lambda_g = \frac{c}{f\sqrt{\varepsilon_{\text{eff}}}}"
)

st.markdown(f"**2. Equações de Síntese — {filter_type} ({structure})**")
if structure == "Impedância em Degraus (Stepped-Impedance)":
    st.latex(r"\theta_L = \frac{g_k Z_0}{Z_{\text{alta}}}, \qquad \theta_C = \frac{g_k Z_{\text{baixa}}}{Z_0}, \qquad l = \frac{\theta \lambda_g}{2\pi}")
elif structure == "Tocos em Aberto (Open Stubs)":
    st.latex(r"\theta_L = \frac{g_k Z_0}{Z_{\text{alta}}}, \qquad \theta_s = \arctan\!\left(\frac{g_k Z_{\text{baixa}}}{Z_0}\right)")
elif structure == "Tocos Radiais (Radial / Butterfly Stubs)":
    st.latex(
        r"Z_{\text{in,rad}}(f) = j \frac{\eta_0 h}{\alpha r_i \sqrt{\varepsilon_{\text{eff}}}} \cdot "
        r"\frac{J_0(k r_i) Y_1(k r_o) - Y_0(k r_i) J_1(k r_o)}{J_1(k r_i) Y_1(k r_o) - Y_1(k r_i) J_1(k r_o)}, \qquad "
        r"B_{\text{alvo}} = \frac{g_k}{m Z_0} \; (m = 1 \text{ simples},\; 2 \text{ butterfly})"
    )
elif structure == "Tocos em Curto (Short-Circuit Stubs)":
    st.latex(
        r"Y_{\text{curto}}(f) = -j\frac{1}{Z_s}\cot(\beta l), \qquad Z_{s,k} = \frac{Z_0}{g_k}, \qquad "
        r"l = \frac{\lambda_g}{4}\Big|_{f_0 = 2 f_c}"
    )
elif structure in ("Linhas Acopladas (Coupled Lines)", "Linhas Acopladas em Paralelo", "Ressoadores em Grampo (Hairpin)", "Interdigital e Combline"):
    st.latex(
        r"Z_0 J_{01} = \sqrt{\frac{\pi \Delta}{2 g_1}}, \qquad Z_0 J_{k,k+1} = \frac{\pi \Delta}{2\sqrt{g_k g_{k+1}}}, \qquad "
        r"Z_{0e,o} = Z_0\left[1 \pm Z_0 J + (Z_0 J)^2\right]"
    )
    if structure == "Ressoadores em Grampo (Hairpin)":
        st.latex(r"L_{\text{braço}} = \frac{\lambda_g}{4}, \qquad Q_e = \frac{g_1}{\Delta}, \qquad t = \frac{2 L_{\text{braço}}}{\pi}\arcsin\!\left(\sqrt{\frac{\pi}{2 Q_e}}\right)")
    elif structure == "Interdigital e Combline":
        st.latex(r"L_{\text{interdigital}} = \frac{\lambda_g}{4}, \qquad L_{\text{combline}} = \frac{\lambda_g}{8} \;\text{ com }\; C_L = \frac{1}{\omega_0 Z_0 \tan(\theta_0)}")
elif structure == "Terra Defeituoso (DGS)":
    st.latex(r"C_k = \frac{1}{g_k Z_0 \omega_c} \;\text{(gap série)}, \qquad L_k = \frac{Z_0}{g_k \omega_c} \;\text{(fenda DGS shunt)}")
elif structure == "Tocos em Aberto de λ/4":
    st.latex(r"Y_{\text{aberto}}(f) = j\frac{1}{Z_s}\tan(\beta l), \qquad Z_{s,k} = \frac{Z_0}{g_k \tan(\pi \Delta / 4)}, \qquad l = \frac{\lambda_g}{4}\Big|_{f_0}")
else:
    st.latex(
        r"L_{\text{eq},k} = \frac{g_k Z_0 \text{BW}}{\omega_0^2}, \qquad C_{\text{eq},k} = \frac{1}{g_k Z_0 \text{BW}}, \qquad "
        r"Z_{\text{tanque}}(f) = \left(j\omega C_{\text{eq}} + \frac{1}{j\omega L_{\text{eq}}}\right)^{-1}"
    )

st.markdown("**3. Parâmetros $S$ via Matriz ABCD em Cascata**")
st.latex(
    r"\begin{bmatrix} A & B \\ C & D \end{bmatrix} = \prod_{i} \mathbf{T}_i, \qquad "
    r"S_{21}(f) = \frac{2\sqrt{Z_0 R_L}}{A R_L + B + C Z_0 R_L + D Z_0}, \qquad "
    r"S_{11}(f) = \frac{A R_L + B - C Z_0 R_L - D Z_0}{A R_L + B + C Z_0 R_L + D Z_0}"
)

st.divider()

# 5. Exportação para Ansys HFSS, Ansys Circuit e CAD (DXF)
st.subheader("Exportação para Ansys HFSS, Ansys Circuit e CAD (DXF)")

base_name = f"filtro_{design['filter_class']}_{order}ord".replace(" ", "_").lower()
hfss_py = generate_hfss_script(design, er, z0, freqs_hz)
circuit_cir = generate_ansys_circuit_netlist(design, er, z0, freqs_hz)
touchstone_s2p = generate_touchstone_s2p(
    freqs_hz, s21_db, s11_db, phase_deg, z0, f"{filter_type} - {structure}"
)
layout_dxf = generate_dxf_layout(design)

exp1, exp2, exp3, exp4 = st.columns(4)
with exp1:
    st.download_button(
        label="Ansys HFSS 3D (.py)",
        data=hfss_py,
        file_name=f"{base_name}_hfss.py",
        mime="text/x-python",
        use_container_width=True,
    )
    st.caption("No AEDT: **Tools → Run Script...**")

with exp2:
    st.download_button(
        label="Ansys Circuit (.cir)",
        data=circuit_cir,
        file_name=f"{base_name}_circuit.cir",
        mime="text/plain",
        use_container_width=True,
    )
    st.caption("No AEDT: **File → Import → Nexxim Netlist**")

with exp3:
    st.download_button(
        label="Touchstone (.s2p)",
        data=touchstone_s2p,
        file_name=f"{base_name}.s2p",
        mime="text/plain",
        use_container_width=True,
    )
    st.caption("Bloco **N-Port** ou sobreposição de curvas S.")

with exp4:
    st.download_button(
        label="Layout 2D CAD (.dxf)",
        data=layout_dxf,
        file_name=f"{base_name}_layout.dxf",
        mime="application/dxf",
        use_container_width=True,
    )
    st.caption("Camadas em mm para **CST, HFSS, ADS, KiCad e CNC**.")
