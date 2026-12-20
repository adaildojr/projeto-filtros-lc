import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from filter_engine import synthesize_lc, compute_bode, scale_time_axis
from schematic import draw_filter_schematic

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
    "Chebyshev Tipo II": "Faixa passante plana (sem ripple) e ondulação na faixa de rejeição, obtida com zeros de transmissão finitos (tanques LC).",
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
                bbox=dict(boxstyle="round,pad=0
