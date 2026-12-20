import numpy as np
from scipy import optimize, signal
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from filter_engine import (
    butterworth_g_values,
    chebyshev_g_values,
    bessel_g_values,
)

C0 = 299792458.0  # Velocidade da luz no vácuo (m/s)

SUBSTRATE_PRESETS = {
    "FR-4 (εr = 4.4, h = 1.6 mm)": {"er": 4.4, "h_mm": 1.6, "t_mm": 0.035},
    "Rogers RO4003C (εr = 3.55, h = 0.813 mm)": {"er": 3.55, "h_mm": 0.813, "t_mm": 0.035},
    "Rogers RO4350B (εr = 3.66, h = 0.762 mm)": {"er": 3.66, "h_mm": 0.762, "t_mm": 0.035},
    "Rogers RT/duroid 5880 (εr = 2.2, h = 0.787 mm)": {"er": 2.2, "h_mm": 0.787, "t_mm": 0.035},
    "Personalizado": {"er": 4.4, "h_mm": 1.6, "t_mm": 0.035},
}


def microstrip_synthesis(zc: float, er: float, h_mm: float) -> dict:
    """
    Calcula largura W (mm) e permissividade efetiva (er_eff) de uma linha
    de microfita simples para impedância característica Zc (Pozar).
    """
    A = (zc / 60.0) * np.sqrt((er + 1.0) / 2.0) + ((er - 1.0) / (er + 1.0)) * (
        0.23 + 0.11 / er
    )
    B = (377.0 * np.pi) / (2.0 * zc * np.sqrt(er))

    exp_2a = np.exp(2.0 * A)
    wh_narrow = (8.0 * np.exp(A)) / (exp_2a - 2.0) if exp_2a > 2.0 else 10.0

    if wh_narrow < 2.0:
        wh = wh_narrow
    else:
        wh = (2.0 / np.pi) * (
            B
            - 1.0
            - np.log(2.0 * B - 1.0)
            + ((er - 1.0) / (2.0 * er)) * (np.log(B - 1.0) + 0.39 - 0.61 / er)
        )

    er_eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / wh)
    w_mm = wh * h_mm
    return {"w_mm": float(w_mm), "wh": float(wh), "er_eff": float(er_eff)}


def coupled_er_eff_kirschning_jansen(w_h: float, s_h: float, er: float) -> tuple[float, float]:
    """
    Calcula as permissividades efetivas de modo par (er_eff_e) e ímpar (er_eff_o)
    para linhas acopladas em microfita (Kirschning & Jansen, 1984).
    """
    u = max(w_h, 1e-4)
    g = max(s_h, 1e-4)

    er_eff_single = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / u)

    # Modo par
    v = (u * (20.0 + g**2)) / (10.0 + g**2) + g * np.exp(-g)
    a_e = (
        1.0
        + (1.0 / 49.0) * np.log((v**4 + (v / 52.0) ** 2) / (v**4 + 0.432))
        + (1.0 / 18.7) * np.log(1.0 + (v / 18.1) ** 3)
    )
    b_e = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff_e = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / v) ** (-a_e * b_e)

    # Modo ímpar
    a_o = 0.7287 * (er_eff_single - 0.5 * (er + 1.0)) * (1.0 - np.exp(-0.179 * u))
    b_o = (0.747 * er) / (0.15 + er)
    c_o = b_o - (b_o - 0.207) * np.exp(-0.414 * u)
    d_o = 0.593 + 0.694 * np.exp(-0.562 * u)
    er_eff_o = (0.5 * (er + 1.0) + a_o - er_eff_single) * np.exp(-c_o * (g**d_o)) + er_eff_single

    return float(er_eff_e), float(er_eff_o)


def coupled_microstrip_synthesis(z0e: float, z0o: float, er: float, h_mm: float) -> dict:
    """
    Sintetiza largura W (mm) e espaçamento S (mm) de um par de linhas acopladas
    a partir de Z0e e Z0o usando as equações de Akhtarzad (Hong & Lancaster).
    """
    w_se = microstrip_synthesis(z0e / 2.0, er, h_mm)["wh"]
    w_so = microstrip_synthesis(z0o / 2.0, er, h_mm)["wh"]

    cosh_wse = np.cosh(0.5 * np.pi * w_se)
    k_er = 4.0 / (1.0 + er / 2.0) if er <= 6.0 else 1.0

    def eval_w_from_s(s_h: float) -> tuple[float, float, float]:
        g_p = np.cosh(0.5 * np.pi * s_h)
        h_p = 0.5 * ((g_p + 1.0) * cosh_wse + g_p - 1.0)
        w_h = (1.0 / np.pi) * np.arccosh(max(h_p, 1.0 + 1e-12)) - 0.5 * s_h
        return w_h, g_p, h_p

    def residual(s_h: float) -> float:
        w_h, g_p, h_p = eval_w_from_s(s_h)
        arg1 = (2.0 * h_p - g_p - 1.0) / max(g_p - 1.0, 1e-12)
        term1 = (2.0 / np.pi) * np.arccosh(max(arg1, 1.0 + 1e-12))
        term2 = (k_er / np.pi) * np.arccosh(max(1.0 + 2.0 * max(w_h, 1e-6) / s_h, 1.0 + 1e-12))
        return float((term1 + term2) - w_so)

    s_low, s_high = 1e-4, 15.0
    if residual(s_low) * residual(s_high) < 0:
        s_h_sol = optimize.brentq(residual, s_low, s_high, xtol=1e-6)
    else:
        res = optimize.minimize_scalar(lambda x: abs(residual(x)), bounds=(1e-4, 15.0), method="bounded")
        s_h_sol = float(res.x)

    w_h_sol, _, _ = eval_w_from_s(s_h_sol)
    w_h_sol = max(w_h_sol, 1e-4)

    er_eff_e, er_eff_o = coupled_er_eff_kirschning_jansen(w_h_sol, s_h_sol, er)
    er_eff_mean = ((np.sqrt(er_eff_e) + np.sqrt(er_eff_o)) / 2.0) ** 2

    return {
        "w_mm": float(w_h_sol * h_mm),
        "s_mm": float(s_h_sol * h_mm),
        "wh": float(w_h_sol),
        "sh": float(s_h_sol),
        "er_eff_e": er_eff_e,
        "er_eff_o": er_eff_o,
        "er_eff_mean": float(er_eff_mean),
    }


def get_lowpass_g_values(response_type: str, order: int, ripple_db: float = 0.5) -> tuple[list[float], float]:
    """Retorna (g_list, r_load_norm) para o protótipo passa-baixa."""
    if response_type == "Butterworth":
        return butterworth_g_values(order), 1.0
    if response_type == "Chebyshev Tipo I":
        return chebyshev_g_values(order, ripple_db)
    if response_type == "Bessel":
        return bessel_g_values(order), 1.0
    raise ValueError(f"Resposta não suportada: {response_type}")


def synthesize_microstrip_filter(
    topology: str,
    response_type: str,
    order: int,
    z0: float,
    er: float,
    h_mm: float,
    fc_hz: float | None = None,
    f1_hz: float | None = None,
    f2_hz: float | None = None,
    z_high: float = 120.0,
    z_low: float = 20.0,
    ripple_db: float = 0.5,
    first_element: str = "Série (Indutor)",
) -> dict:
    """
    Sintetiza o filtro em microfita planar para:
      - 'Degraus (Stepped-Impedance)'        [Passa-Baixa]
      - 'Open Stubs (Stubs Abertos)'         [Passa-Baixa]
      - 'Linhas Acopladas (Edge-Coupled)'    [Passa-Faixa]
    """
    g_list, r_load_norm = get_lowpass_g_values(response_type, order, ripple_db)
    line_z0 = microstrip_synthesis(z0, er, h_mm)
    line_zh = microstrip_synthesis(z_high, er, h_mm)
    line_zl = microstrip_synthesis(z_low, er, h_mm)

    sections = []
    warnings = []

    if topology == "Linhas Acopladas (Edge-Coupled)":
        f0_hz = float(np.sqrt(f1_hz * f2_hz))
        fbw = float((f2_hz - f1_hz) / f0_hz)

        if fbw > 0.35:
            warnings.append(
                f"Largura de banda fracionária FBW = {fbw * 100:.1f}% é elevada para linhas acopladas "
                "paralelas em borda; os espaçamentos S podem ficar muito estreitos para fabricação."
            )

        # Inversores de admitância normalizados Z0 * J_{k, k+1} para k = 0..N
        j_norm = []
        j_norm.append(np.sqrt((np.pi * fbw) / (2.0 * g_list[0])))
        for k in range(order - 1):
            j_norm.append((np.pi * fbw) / (2.0 * np.sqrt(g_list[k] * g_list[k + 1])))
        j_norm.append(np.sqrt((np.pi * fbw) / (2.0 * g_list[-1] * r_load_norm)))

        for idx, z0j in enumerate(j_norm, start=1):
            z0e = z0 * (1.0 + z0j + z0j**2)
            z0o = z0 * (1.0 - z0j + z0j**2)
            geom = coupled_microstrip_synthesis(z0e, z0o, er, h_mm)

            # Comprimento elétrico de λg/4 na frequência central f0
            l_mm = (C0 / (4.0 * f0_hz * np.sqrt(geom["er_eff_mean"]))) * 1e3

            if geom["s_mm"] < 0.15:
                warnings.append(
                    f"Seção {idx}: espaçamento S = {geom['s_mm']:.3f} mm (< 0.15 mm), difícil de fresar/corroer."
                )

            sections.append(
                {
                    "Seção": idx,
                    "kind": "coupled_section",
                    "Z0·J": float(z0j),
                    "Z0e (Ω)": float(z0e),
                    "Z0o (Ω)": float(z0o),
                    "ε_eff,e": geom["er_eff_e"],
                    "ε_eff,o": geom["er_eff_o"],
                    "W (mm)": geom["w_mm"],
                    "S (mm)": geom["s_mm"],
                    "L (mm)": float(l_mm),
                }
            )

        return {
            "topology": topology,
            "filter_class": "bandpass",
            "sections": sections,
            "line_z0": line_z0,
            "line_zh": line_zh,
            "line_zl": line_zl,
            "r_load": z0,
            "f0_hz": f0_hz,
            "fbw": fbw,
            "warnings": warnings,
            "h_mm": h_mm,
        }

    # --- Topologias Passa-Baixa (Degraus e Open Stubs) ---
    r_load = z0 * r_load_norm
    start_series = first_element.startswith("Série")
    lambda_g_zh_mm = (C0 / (fc_hz * np.sqrt(line_zh["er_eff"]))) * 1e3
    lambda_g_zl_mm = (C0 / (fc_hz * np.sqrt(line_zl["er_eff"]))) * 1e3

    for idx, g in enumerate(g_list, start=1):
        is_series = (idx % 2 == 1) if start_series else (idx % 2 == 0)

        if is_series:
            theta_rad = (g * z0) / z_high
            theta_deg = np.degrees(theta_rad)
            l_mm = (theta_rad / (2.0 * np.pi)) * lambda_g_zh_mm
            if theta_deg > 45.0:
                warnings.append(
                    f"Seção {idx} (Indutiva): θ = {theta_deg:.1f}° (> 45°). Considere aumentar Z_alta."
                )
            sections.append(
                {
                    "Estágio": idx,
                    "kind": "series_line",
                    "Elemento": "Linha Série (Indutiva)",
                    "g_k": g,
                    "Zc (Ω)": z_high,
                    "ε_eff": line_zh["er_eff"],
                    "θ (°)": theta_deg,
                    "W (mm)": line_zh["w_mm"],
                    "L (mm)": l_mm,
                }
            )
        else:
            if topology == "Degraus (Stepped-Impedance)":
                theta_rad = (g * z_low) / z0
                theta_deg = np.degrees(theta_rad)
                l_mm = (theta_rad / (2.0 * np.pi)) * lambda_g_zl_mm
                if theta_deg > 45.0:
                    warnings.append(
                        f"Seção {idx} (Capacitiva): θ = {theta_deg:.1f}° (> 45°). Considere reduzir Z_baixa."
                    )
                sections.append(
                    {
                        "Estágio": idx,
                        "kind": "shunt_step",
                        "Elemento": "Linha Larga (Capacitiva)",
                        "g_k": g,
                        "Zc (Ω)": z_low,
                        "ε_eff": line_zl["er_eff"],
                        "θ (°)": theta_deg,
                        "W (mm)": line_zl["w_mm"],
                        "L (mm)": l_mm,
                    }
                )
            elif topology == "Open Stubs (Stubs Abertos)":
                theta_rad = np.arctan((g * z_low) / z0)
                theta_deg = np.degrees(theta_rad)
                l_mm = (theta_rad / (2.0 * np.pi)) * lambda_g_zl_mm
                sections.append(
                    {
                        "Estágio": idx,
                        "kind": "open_stub",
                        "Elemento": "Open Stub Shunt (C)",
                        "g_k": g,
                        "Zc (Ω)": z_low,
                        "ε_eff": line_zl["er_eff"],
                        "θ (°)": theta_deg,
                        "W (mm)": line_zl["w_mm"],
                        "L (mm)": l_mm,
                    }
                )

    return {
        "topology": topology,
        "filter_class": "lowpass",
        "sections": sections,
        "line_z0": line_z0,
        "line_zh": line_zh,
        "line_zl": line_zl,
        "r_load": r_load,
        "warnings": warnings,
        "h_mm": h_mm,
    }


def simulate_abcd_response(
    design: dict,
    freqs_hz: np.ndarray,
    z0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula |S21| (dB), |S11| (dB) e fase de S21 (°) via matriz ABCD em cascata.
    """
    n_pts = len(freqs_hz)
    A = np.ones(n_pts, dtype=complex)
    B = np.zeros(n_pts, dtype=complex)
    C = np.zeros(n_pts, dtype=complex)
    D = np.ones(n_pts, dtype=complex)

    for sec in design["sections"]:
        kind = sec["kind"]
        if kind in ("series_line", "shunt_step"):
            zc = sec["Zc (Ω)"]
            l_m = sec["L (mm)"] * 1e-3
            beta = (2.0 * np.pi * freqs_hz * np.sqrt(sec["ε_eff"])) / C0
            bl = beta * l_m
            a_i = np.cos(bl)
            b_i = 1j * zc * np.sin(bl)
            c_i = 1j * (1.0 / zc) * np.sin(bl)
            d_i = np.cos(bl)

        elif kind == "open_stub":
            zc = sec["Zc (Ω)"]
            l_m = sec["L (mm)"] * 1e-3
            beta = (2.0 * np.pi * freqs_hz * np.sqrt(sec["ε_eff"])) / C0
            y_stub = 1j * (1.0 / zc) * np.tan(beta * l_m)
            a_i = np.ones(n_pts, dtype=complex)
            b_i = np.zeros(n_pts, dtype=complex)
            c_i = y_stub
            d_i = np.ones(n_pts, dtype=complex)

        elif kind == "coupled_section":
            z0e = sec["Z0e (Ω)"]
            z0o = sec["Z0o (Ω)"]
            l_m = sec["L (mm)"] * 1e-3
            th_e = (2.0 * np.pi * freqs_hz * np.sqrt(sec["ε_eff,e"]) / C0) * l_m
            th_o = (2.0 * np.pi * freqs_hz * np.sqrt(sec["ε_eff,o"]) / C0) * l_m

            sin_e = np.where(np.abs(np.sin(th_e)) < 1e-12, 1e-12, np.sin(th_e))
            sin_o = np.where(np.abs(np.sin(th_o)) < 1e-12, 1e-12, np.sin(th_o))

            z11 = -0.5j * (z0e * (np.cos(th_e) / sin_e) + z0o * (np.cos(th_o) / sin_o))
            z21 = -0.5j * (z0e / sin_e - z0o / sin_o)
            z21 = np.where(np.abs(z21) < 1e-12, 1e-12 + 0j, z21)

            a_i = z11 / z21
            b_i = (z11**2 - z21**2) / z21
            c_i = 1.0 / z21
            d_i = a_i

        A_new = A * a_i + B * c_i
        B_new = A * b_i + B * d_i
        C_new = C * a_i + D * c_i
        D_new = C * b_i + D * d_i
        A, B, C, D = A_new, B_new, C_new, D_new

    r_l = design["r_load"]
    denom = A * r_l + B + C * z0 * r_l + D * z0
    s21 = (2.0 * np.sqrt(z0 * r_l)) / denom
    s11 = (A * r_l + B - C * z0 * r_l - D * z0) / denom

    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))
    phase_deg = np.degrees(np.unwrap(np.angle(s21)))
    return s21_db, s11_db, phase_deg


def simulate_ideal_lc_filter(
    filter_class: str,
    response_type: str,
    order: int,
    freqs_hz: np.ndarray,
    fc_hz: float | None = None,
    f1_hz: float | None = None,
    f2_hz: float | None = None,
    ripple_db: float = 0.5,
) -> np.ndarray:
    """Resposta ideal |H(jω)| (dB) do protótipo LC concentrado para comparação."""
    btype = "bandpass" if filter_class == "bandpass" else "lowpass"
    wn = [2.0 * np.pi * f1_hz, 2.0 * np.pi * f2_hz] if filter_class == "bandpass" else 2.0 * np.pi * fc_hz

    if response_type == "Butterworth":
        b, a = signal.butter(order, wn, btype=btype, analog=True)
    elif response_type == "Chebyshev Tipo I":
        b, a = signal.cheby1(order, ripple_db, wn, btype=btype, analog=True)
    elif response_type == "Bessel":
        b, a = signal.bessel(order, wn, btype=btype, analog=True, norm="mag")
    else:
        raise ValueError("Resposta inválida.")
    _, h = signal.freqs(b, a, worN=2.0 * np.pi * freqs_hz)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def draw_microstrip_layout(design: dict):
    """Renderiza o layout planar 2D em escala real (mm) do filtro em microfita."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    copper = "#D97706"
    edge = "#78350F"

    w0 = design["line_z0"]["w_mm"]
    feed_len = max(4.0, 2.5 * w0)

    if design["filter_class"] == "bandpass":
        x_cursor = 0.0
        y_center = 0.0

        # Alimentação de entrada (Z0)
        ax.add_patch(Rectangle((x_cursor, y_center - w0 / 2.0), feed_len, w0, facecolor=copper, edgecolor=edge, lw=1.0))
        ax.text(x_cursor + feed_len / 2.0, y_center - w0 / 2.0 - 1.2, f"Z0\nW={w0:.2f}", ha="center", va="top", fontsize=7.5)
        x_cursor += feed_len

        y_min, y_max = y_center - w0 / 2.0, y_center + w0 / 2.0

        for idx, sec in enumerate(design["sections"]):
            w = sec["W (mm)"]
            s = sec["S (mm)"]
            l = sec["L (mm)"]

            ax.add_patch(Rectangle((x_cursor, y_center - w / 2.0), l, w, facecolor=copper, edgecolor=edge, lw=1.0))

            y_next = y_center + w + s
            ax.add_patch(Rectangle((x_cursor, y_next - w / 2.0), l, w, facecolor=copper, edgecolor=edge, lw=1.0))

            ax.text(
                x_cursor + l / 2.0,
                y_next + w / 2.0 + 0.8,
                f"S{idx + 1}\nL={l:.2f} | W={w:.2f}\nS={s:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )

            y_min = min(y_min, y_center - w / 2.0)
            y_max = max(y_max, y_next + w / 2.0)

            x_cursor += l
            y_center = y_next

        # Alimentação de saída (Z0)
        ax.add_patch(Rectangle((x_cursor, y_center - w0 / 2.0), feed_len, w0, facecolor=copper, edgecolor=edge, lw=1.0))
        ax.text(x_cursor + feed_len / 2.0, y_center - w0 / 2.0 - 1.2, f"Z0\nW={w0:.2f}", ha="center", va="top", fontsize=7.5)
        x_cursor += feed_len
        y_min = min(y_min, y_center - w0 / 2.0)
        y_max = max(y_max, y_center + w0 / 2.0)

        ax.set_facecolor("#F3F4F6")
        ax.set_aspect("equal", adjustable="datalim")
        pad_x = max(3.0, 0.06 * x_cursor)
        pad_y = max(4.5, 0.35 * (y_max - y_min))
        ax.set_xlim(-pad_x, x_cursor + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        ax.set_xlabel("Comprimento X (mm)")
        ax.set_ylabel("Largura Y (mm)")
        ax.set_title(
            f"Layout Planar 2D — {design['topology']} (Comprimento total ≈ {x_cursor:.2f} mm)"
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        fig.tight_layout()
        return fig

    # --- Layout para Passa-Baixa (Degraus e Open Stubs) ---
    wh = design["line_zh"]["w_mm"]
    x_cursor = 0.0
    y_extent = max(w0, 4.0)

    ax.add_patch(Rectangle((x_cursor, -w0 / 2.0), feed_len, w0, facecolor=copper, edgecolor=edge, lw=1.0))
    ax.text(x_cursor + feed_len / 2.0, -w0 / 2.0 - 1.2, f"Z0\nW={w0:.2f}", ha="center", va="top", fontsize=7.5)
    x_cursor += feed_len

    stub_count = 0
    for sec in design["sections"]:
        kind = sec["kind"]
        idx = sec["Estágio"]

        if kind in ("series_line", "shunt_step"):
            w = sec["W (mm)"]
            l = sec["L (mm)"]
            ax.add_patch(Rectangle((x_cursor, -w / 2.0), l, w, facecolor=copper, edgecolor=edge, lw=1.0))
            label_y = w / 2.0 + 0.8 if kind == "shunt_step" else -w / 2.0 - 0.9
            va = "bottom" if kind == "shunt_step" else "top"
            ax.text(
                x_cursor + l / 2.0,
                label_y,
                f"S{idx}\nL={l:.2f}\nW={w:.2f}",
                ha="center",
                va=va,
                fontsize=7.2,
            )
            x_cursor += l
            y_extent = max(y_extent, w / 2.0)

        elif kind == "open_stub":
            w = sec["W (mm)"]
            l = sec["L (mm)"]
            direction = 1.0 if stub_count % 2 == 0 else -1.0
            stub_count += 1

            ax.add_patch(Rectangle((x_cursor, -wh / 2.0), w, wh, facecolor=copper, edgecolor=edge, lw=0.8))
            y0 = wh / 2.0 if direction > 0 else -(wh / 2.0 + l)
            ax.add_patch(Rectangle((x_cursor, y0), w, l, facecolor=copper, edgecolor=edge, lw=1.0))

            tip_y = (wh / 2.0 + l + 0.8) if direction > 0 else -(wh / 2.0 + l + 0.8)
            va = "bottom" if direction > 0 else "top"
            ax.text(
                x_cursor + w / 2.0,
                tip_y,
                f"Stub {idx}\nL={l:.2f}\nW={w:.2f}",
                ha="center",
                va=va,
                fontsize=7.2,
            )
            x_cursor += w
            y_extent = max(y_extent, wh / 2.0 + l)

    ax.add_patch(Rectangle((x_cursor, -w0 / 2.0), feed_len, w0, facecolor=copper, edgecolor=edge, lw=1.0))
    ax.text(x_cursor + feed_len / 2.0, -w0 / 2.0 - 1.2, f"Z0\nW={w0:.2f}", ha="center", va="top", fontsize=7.5)
    x_cursor += feed_len

    ax.set_facecolor("#F3F4F6")
    ax.set_aspect("equal", adjustable="datalim")
    pad_x = max(3.0, 0.08 * x_cursor)
    pad_y = max(4.5, 0.35 * y_extent)
    ax.set_xlim(-pad_x, x_cursor + pad_x)
    ax.set_ylim(-(y_extent + pad_y), y_extent + pad_y)
    ax.set_xlabel("Comprimento X (mm)")
    ax.set_ylabel("Largura Y (mm)")
    ax.set_title(f"Layout Planar 2D em Microfita — {design['topology']} (Comprimento total ≈ {x_cursor:.2f} mm)")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig
