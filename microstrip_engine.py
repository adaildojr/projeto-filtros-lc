import numpy as np
from scipy import optimize, signal, special
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

from filter_engine import (
    butterworth_g_values,
    chebyshev_g_values,
    bessel_g_values,
)

C0 = 299792458.0  # Velocidade da luz no vácuo (m/s)
ETA0 = 120.0 * np.pi  # Impedância intrínseca do espaço livre (Ω)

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
    de microfita para uma impedância característica Zc (equações de Pozar).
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


def microstrip_er_eff_from_w(w_mm: float, er: float, h_mm: float) -> float:
    """Calcula a permissividade efetiva dada a largura física W (mm)."""
    wh = max(w_mm / h_mm, 1e-4)
    return float((er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / wh))


def radial_stub_admittance(
    freq_hz: np.ndarray | float,
    r_i_m: float,
    r_o_m: float,
    alpha_rad: float,
    h_m: float,
    er_eff: float,
) -> np.ndarray | complex:
    """
    Admitância de entrada Y_in(f) de um stub radial em circuito aberto
    pelo modelo de linha de transmissão radial (funções de Bessel).
    """
    k = (2.0 * np.pi * freq_hz * np.sqrt(er_eff)) / C0
    xi = np.maximum(k * r_i_m, 1e-9)
    xo = np.maximum(k * r_o_m, 1e-9)

    num = special.jv(0, xi) * special.yv(1, xo) - special.yv(0, xi) * special.jv(1, xo)
    den = special.jv(1, xi) * special.yv(1, xo) - special.yv(1, xi) * special.jv(1, xo)

    z_in = 1j * (ETA0 * h_m / (alpha_rad * r_i_m * np.sqrt(er_eff))) * (num / den)
    return 1.0 / z_in


def solve_radial_stub_outer_radius(
    b_target: float,
    fc_hz: float,
    r_i_mm: float,
    alpha_deg: float,
    er: float,
    h_mm: float,
) -> tuple[float, float, bool]:
    """
    Determina o raio externo r_o (mm) de um radial stub para sintetizar
    a susceptância capacitiva b_target na frequência de corte fc.
    """
    alpha_rad = np.radians(alpha_deg)
    r_i_m = r_i_mm * 1e-3
    h_m = h_mm * 1e-3

    er_eff_est = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * 0.8
    lambda_g_mm = (C0 / (fc_hz * np.sqrt(er_eff_est))) * 1e3

    r_grid = np.linspace(r_i_mm + 0.05, r_i_mm + 0.38 * lambda_g_mm, 400)
    prev_r = r_grid[0]
    w_avg_0 = alpha_rad * 0.5 * (r_i_mm + prev_r)
    er_0 = microstrip_er_eff_from_w(w_avg_0, er, h_mm)
    prev_val = np.imag(radial_stub_admittance(fc_hz, r_i_m, prev_r * 1e-3, alpha_rad, h_m, er_0)) - b_target

    bracket = None
    for r_curr in r_grid[1:]:
        w_avg = alpha_rad * 0.5 * (r_i_mm + r_curr)
        er_curr = microstrip_er_eff_from_w(w_avg, er, h_mm)
        b_curr = np.imag(radial_stub_admittance(fc_hz, r_i_m, r_curr * 1e-3, alpha_rad, h_m, er_curr))
        val_curr = b_curr - b_target

        if prev_val < 0.0 <= val_curr and (b_curr - (prev_val + b_target)) > 0:
            bracket = (prev_r, r_curr)
            break
        prev_r, prev_val = r_curr, val_curr

    if bracket is None:
        r_fallback = r_i_mm + 0.15 * lambda_g_mm
        er_fb = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + r_fallback), er, h_mm)
        return float(r_fallback), float(er_fb), False

    def residual(r_mm: float) -> float:
        w_avg = alpha_rad * 0.5 * (r_i_mm + r_mm)
        er_c = microstrip_er_eff_from_w(w_avg, er, h_mm)
        b_val = np.imag(radial_stub_admittance(fc_hz, r_i_m, r_mm * 1e-3, alpha_rad, h_m, er_c))
        return float(b_val - b_target)

    r_sol = optimize.brentq(residual, bracket[0], bracket[1], xtol=1e-5)
    er_sol = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + r_sol), er, h_mm)
    return float(r_sol), float(er_sol), True


def get_lowpass_g_values(response_type: str, order: int, ripple_db: float = 0.5) -> tuple[list[float], float]:
    """Retorna (g_list, r_load_norm) para o protótipo passa-baixa."""
    if response_type == "Butterworth":
        return butterworth_g_values(order), 1.0
    if response_type == "Chebyshev Tipo I":
        return chebyshev_g_values(order, ripple_db)
    if response_type == "Bessel":
        return bessel_g_values(order), 1.0
    raise ValueError(f"Resposta não suportada: {response_type}")


def synthesize_microstrip_lowpass(
    topology: str,
    response_type: str,
    order: int,
    fc_hz: float,
    z0: float,
    er: float,
    h_mm: float,
    z_high: float = 120.0,
    z_low: float = 20.0,
    ripple_db: float = 0.5,
    first_element: str = "Série (Indutor)",
    radial_angle_deg: float = 60.0,
    radial_ri_mm: float = 0.5,
) -> dict:
    """
    Sintetiza o filtro passa-baixa em microfita para:
      - 'Degraus (Stepped-Impedance)'
      - 'Open Stubs (Stubs Abertos)'
      - 'Radial Stubs (Simples)'
      - 'Butterfly Radial Stubs (Duplos Simétricos)'
    """
    g_list, r_load_norm = get_lowpass_g_values(response_type, order, ripple_db)
    r_load = z0 * r_load_norm
    start_series = first_element.startswith("Série")

    line_z0 = microstrip_synthesis(z0, er, h_mm)
    line_zh = microstrip_synthesis(z_high, er, h_mm)
    line_zl = microstrip_synthesis(z_low, er, h_mm)

    lambda_g_zh_mm = (C0 / (fc_hz * np.sqrt(line_zh["er_eff"]))) * 1e3
    lambda_g_zl_mm = (C0 / (fc_hz * np.sqrt(line_zl["er_eff"]))) * 1e3

    sections = []
    warnings = []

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
                    "r_i (mm)": None,
                    "r_o (mm)": None,
                    "α (°)": None,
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
                        "r_i (mm)": None,
                        "r_o (mm)": None,
                        "α (°)": None,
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
                        "r_i (mm)": None,
                        "r_o (mm)": None,
                        "α (°)": None,
                    }
                )

            elif topology == "Radial Stubs (Simples)":
                b_target = g / z0
                r_o_mm, er_rad, ok = solve_radial_stub_outer_radius(
                    b_target, fc_hz, radial_ri_mm, radial_angle_deg, er, h_mm
                )
                if not ok:
                    warnings.append(
                        f"Seção {idx} (Radial Stub): solução próxima da ressonância; ajuste o ângulo α ou r_i."
                    )
                sections.append(
                    {
                        "Estágio": idx,
                        "kind": "radial_stub",
                        "Elemento": "Radial Stub Shunt (C)",
                        "g_k": g,
                        "Zc (Ω)": np.nan,
                        "ε_eff": er_rad,
                        "θ (°)": np.nan,
                        "W (mm)": np.nan,
                        "L (mm)": r_o_mm - radial_ri_mm,
                        "r_i (mm)": radial_ri_mm,
                        "r_o (mm)": r_o_mm,
                        "α (°)": radial_angle_deg,
                    }
                )

            elif topology == "Butterfly Radial Stubs (Duplos Simétricos)":
                # Dois stubs radiais idênticos em paralelo: cada asa contribui com g_k / (2 * Z0)
                b_target_each = (g / z0) / 2.0
                r_o_mm, er_rad, ok = solve_radial_stub_outer_radius(
                    b_target_each, fc_hz, radial_ri_mm, radial_angle_deg, er, h_mm
                )
                if not ok:
                    warnings.append(
                        f"Seção {idx} (Butterfly Stub): solução próxima da ressonância; ajuste o ângulo α ou r_i."
                    )
                sections.append(
                    {
                        "Estágio": idx,
                        "kind": "butterfly_radial_stub",
                        "Elemento": "Butterfly Radial Stub (2x)",
                        "g_k": g,
                        "Zc (Ω)": np.nan,
                        "ε_eff": er_rad,
                        "θ (°)": np.nan,
                        "W (mm)": np.nan,
                        "L (mm)": r_o_mm - radial_ri_mm,
                        "r_i (mm)": radial_ri_mm,
                        "r_o (mm)": r_o_mm,
                        "α (°)": radial_angle_deg,
                    }
                )

    return {
        "topology": topology,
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

    h_m = design["h_mm"] * 1e-3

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

        elif kind in ("radial_stub", "butterfly_radial_stub"):
            mult = 2.0 if kind == "butterfly_radial_stub" else 1.0
            y_rad = mult * radial_stub_admittance(
                freqs_hz,
                sec["r_i (mm)"] * 1e-3,
                sec["r_o (mm)"] * 1e-3,
                np.radians(sec["α (°)"]),
                h_m,
                sec["ε_eff"],
            )
            a_i = np.ones(n_pts, dtype=complex)
            b_i = np.zeros(n_pts, dtype=complex)
            c_i = y_rad
            d_i = np.ones(n_pts, dtype=complex)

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


def simulate_ideal_lc_lowpass(
    response_type: str,
    order: int,
    fc_hz: float,
    freqs_hz: np.ndarray,
    ripple_db: float = 0.5,
) -> np.ndarray:
    """Resposta ideal |H(jω)| (dB) do protótipo LC concentrado para comparação."""
    wc = 2.0 * np.pi * fc_hz
    if response_type == "Butterworth":
        b, a = signal.butter(order, wc, btype="lowpass", analog=True)
    elif response_type == "Chebyshev Tipo I":
        b, a = signal.cheby1(order, ripple_db, wc, btype="lowpass", analog=True)
    elif response_type == "Bessel":
        b, a = signal.bessel(order, wc, btype="lowpass", analog=True, norm="mag")
    else:
        raise ValueError("Resposta inválida.")
    _, h = signal.freqs(b, a, worN=2.0 * np.pi * freqs_hz)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def draw_microstrip_layout(design: dict):
    """Renderiza o layout planar 2D em escala real (mm) do filtro em microfita."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    copper = "#D97706"
    edge = "#78350F"

    w0 = design["line_z0"]["w_mm"]
    wh = design["line_zh"]["w_mm"]
    feed_len = max(4.0, 2.5 * w0)

    x_cursor = 0.0
    y_extent = max(w0, 4.0)

    # Linha de alimentação de entrada (Z0)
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

        elif kind == "radial_stub":
            ri = sec["r_i (mm)"]
            ro = sec["r_o (mm)"]
            alpha = sec["α (°)"]
            direction = 1.0 if stub_count % 2 == 0 else -1.0
            stub_count += 1

            neck = max(wh, 0.6)
            ax.add_patch(Rectangle((x_cursor, -wh / 2.0), neck, wh, facecolor=copper, edgecolor=edge, lw=0.8))
            cx = x_cursor + neck / 2.0
            cy = (wh / 2.0) if direction > 0 else -(wh / 2.0)

            theta_center = 90.0 if direction > 0 else 270.0
            wedge = Wedge(
                (cx, cy),
                r=ro,
                theta1=theta_center - alpha / 2.0,
                theta2=theta_center + alpha / 2.0,
                width=max(ro - ri, 0.1),
                facecolor=copper,
                edgecolor=edge,
                lw=1.0,
            )
            ax.add_patch(wedge)
            neck_y = cy if direction > 0 else cy - ri
            ax.add_patch(Rectangle((cx - neck / 2.0, neck_y), neck, ri, facecolor=copper, edgecolor=edge, lw=0.8))

            tip_y = (cy + ro + 0.9) if direction > 0 else (cy - ro - 0.9)
            va = "bottom" if direction > 0 else "top"
            ax.text(
                cx,
                tip_y,
                f"Rad {idx}\nro={ro:.2f}\nα={alpha:.0f}°",
                ha="center",
                va=va,
                fontsize=7.2,
            )
            x_cursor += neck
            y_extent = max(y_extent, abs(cy) + ro)

        elif kind == "butterfly_radial_stub":
            ri = sec["r_i (mm)"]
            ro = sec["r_o (mm)"]
            alpha = sec["α (°)"]

            neck = max(wh, 0.6)
            ax.add_patch(Rectangle((x_cursor, -wh / 2.0), neck, wh, facecolor=copper, edgecolor=edge, lw=0.8))
            cx = x_cursor + neck / 2.0

            # Duas asas simétricas (superior em 90° e inferior em 270°)
            for direction, theta_center in [(1.0, 90.0), (-1.0, 270.0)]:
                cy = (wh / 2.0) if direction > 0 else -(wh / 2.0)
                wedge = Wedge(
                    (cx, cy),
                    r=ro,
                    theta1=theta_center - alpha / 2.0,
                    theta2=theta_center + alpha / 2.0,
                    width=max(ro - ri, 0.1),
                    facecolor=copper,
                    edgecolor=edge,
                    lw=1.0,
                )
                ax.add_patch(wedge)
                neck_y = cy if direction > 0 else cy - ri
                ax.add_patch(Rectangle((cx - neck / 2.0, neck_y), neck, ri, facecolor=copper, edgecolor=edge, lw=0.8))

            ax.text(
                cx,
                wh / 2.0 + ro + 0.9,
                f"Bfly {idx}\nro={ro:.2f}\nα={alpha:.0f}°",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
            x_cursor += neck
            y_extent = max(y_extent, wh / 2.0 + ro)

    # Linha de alimentação de saída (Z0)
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
