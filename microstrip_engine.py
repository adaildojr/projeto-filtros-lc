import numpy as np
from scipy import optimize, signal, special
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge, Circle

from filter_engine import (
    butterworth_g_values,
    chebyshev_g_values,
    bessel_g_values,
)

C0 = 299792458.0  # Velocidade da luz no vácuo (m/s)
ETA0 = 120.0 * np.pi  # Impedância intrínseca do espaço livre (Ω)

SUBSTRATE_PRESETS = {
    "FR-4 (εr = 4.4, h = 1.6 mm)": {"er": 4.4, "h_mm": 1.6},
    "Rogers RO4003C (εr = 3.55, h = 0.813 mm)": {"er": 3.55, "h_mm": 0.813},
    "Rogers RO4350B (εr = 3.66, h = 0.762 mm)": {"er": 3.66, "h_mm": 0.762},
    "Rogers RT/duroid 5880 (εr = 2.2, h = 0.787 mm)": {"er": 2.2, "h_mm": 0.787},
    "Personalizado": {"er": 4.4, "h_mm": 1.6},
}

FILTER_CATALOG = {
    "Passa-Baixa (Low-Pass)": {
        "behavior": (
            "Alterna seções de trilhas estreitas (alta impedância / indutivas) com trilhas largas "
            "ou leques abertos (baixa impedância / capacitivos)."
        ),
        "advantages": (
            "Não exige furos/vias ao terra. Degraus são compactos para suprimir harmônicos; "
            "tocos radiais oferecem corte rápido e banda larga."
        ),
        "structures": [
            "Impedância em Degraus (Stepped-Impedance)",
            "Tocos em Aberto (Open Stubs)",
            "Tocos Radiais (Radial / Butterfly Stubs)",
        ],
    },
    "Passa-Alta (High-Pass)": {
        "behavior": (
            "Tocos aterrados desviam baixas frequências como indutores; acoplamentos e fendas no terra "
            "criam capacitância em série."
        ),
        "advantages": (
            "Tocos em curto garantem banda larga (exigem vias); linhas acopladas e DGS dispensam vias, "
            "ideais para integração planar simples."
        ),
        "structures": [
            "Tocos em Curto (Short-Circuit Stubs)",
            "Linhas Acopladas (Coupled Lines)",
            "Terra Defeituoso (DGS)",
        ],
    },
    "Passa-Faixa (Band-Pass)": {
        "behavior": (
            "Ressoadores de λ/2 ou λ/4 acoplados eletromagneticamente entre si transferem energia "
            "apenas na frequência de ressonância."
        ),
        "advantages": (
            "Hairpin dobra as linhas para economizar espaço (sem vias). Interdigital e Combline "
            "(com vias) oferecem excelente rejeição fora da banda."
        ),
        "structures": [
            "Linhas Acopladas em Paralelo",
            "Ressoadores em Grampo (Hairpin)",
            "Interdigital e Combline",
        ],
    },
    "Rejeita-Faixa (Band-Stop / Notch)": {
        "behavior": (
            "Elementos ressonantes acoplados à linha principal refletem um curto-circuito para a linha "
            "apenas na frequência central de rejeição."
        ),
        "advantages": (
            "Spurline e DGS são extremamente compactos (ficam sob ou dentro da própria trilha) e "
            "criam entalhes (notches) muito estreitos e profundos."
        ),
        "structures": [
            "Tocos em Aberto de λ/4",
            "Ressoadores em Anel Aberto (Split-Ring / Spurline)",
            "Fendas DGS Ressonantes",
        ],
    },
}


def microstrip_synthesis(zc: float, er: float, h_mm: float) -> dict:
    """Largura W (mm) e permissividade efetiva (er_eff) para microfita simples (Pozar)."""
    zc = float(np.clip(zc, 5.0, 260.0))
    A = (zc / 60.0) * np.sqrt((er + 1.0) / 2.0) + ((er - 1.0) / (er + 1.0)) * (0.23 + 0.11 / er)
    B = (377.0 * np.pi) / (2.0 * zc * np.sqrt(er))

    exp_2a = np.exp(2.0 * A)
    wh_narrow = (8.0 * np.exp(A)) / (exp_2a - 2.0) if exp_2a > 2.0 else 10.0

    if wh_narrow < 2.0:
        wh = wh_narrow
    else:
        wh = (2.0 / np.pi) * (
            B
            - 1.0
            - np.log(max(2.0 * B - 1.0, 1e-6))
            + ((er - 1.0) / (2.0 * er)) * (np.log(max(B - 1.0, 1e-6)) + 0.39 - 0.61 / er)
        )

    wh = max(float(wh), 1e-3)
    er_eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / wh)
    return {"w_mm": float(wh * h_mm), "wh": wh, "er_eff": float(er_eff)}


def microstrip_er_eff_from_w(w_mm: float, er: float, h_mm: float) -> float:
    wh = max(w_mm / h_mm, 1e-4)
    return float((er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / wh))


def radial_stub_admittance(freq_hz, r_i_m: float, r_o_m: float, alpha_rad: float, h_m: float, er_eff: float):
    """Admitância de entrada Y_in(f) de um stub radial aberto (funções de Bessel)."""
    k = (2.0 * np.pi * freq_hz * np.sqrt(er_eff)) / C0
    xi = np.maximum(k * r_i_m, 1e-9)
    xo = np.maximum(k * r_o_m, 1e-9)

    num = special.jv(0, xi) * special.yv(1, xo) - special.yv(0, xi) * special.jv(1, xo)
    den = special.jv(1, xi) * special.yv(1, xo) - special.yv(1, xi) * special.jv(1, xo)
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)

    z_in = 1j * (ETA0 * h_m / (alpha_rad * r_i_m * np.sqrt(er_eff))) * (num / den)
    return 1.0 / z_in


def solve_radial_stub_outer_radius(
    b_target: float, fc_hz: float, r_i_mm: float, alpha_deg: float, er: float, h_mm: float
) -> tuple[float, float, bool]:
    alpha_rad = np.radians(alpha_deg)
    r_i_m = r_i_mm * 1e-3
    h_m = h_mm * 1e-3

    er_eff_est = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * 0.8
    lambda_g_mm = (C0 / (fc_hz * np.sqrt(er_eff_est))) * 1e3

    r_grid = np.linspace(r_i_mm + 0.05, r_i_mm + 0.38 * lambda_g_mm, 400)
    prev_r = r_grid[0]
    er_0 = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + prev_r), er, h_mm)
    prev_val = np.imag(radial_stub_admittance(fc_hz, r_i_m, prev_r * 1e-3, alpha_rad, h_m, er_0)) - b_target

    bracket = None
    for r_curr in r_grid[1:]:
        er_curr = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + r_curr), er, h_mm)
        b_curr = np.imag(radial_stub_admittance(fc_hz, r_i_m, r_curr * 1e-3, alpha_rad, h_m, er_curr))
        val_curr = b_curr - b_target
        if prev_val < 0.0 <= val_curr and (b_curr - (prev_val + b_target)) > 0:
            bracket = (prev_r, r_curr)
            break
        prev_r, prev_val = r_curr, val_curr

    if bracket is None:
        r_fb = r_i_mm + 0.15 * lambda_g_mm
        er_fb = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + r_fb), er, h_mm)
        return float(r_fb), float(er_fb), False

    def residual(r_mm: float) -> float:
        er_c = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + r_mm), er, h_mm)
        return float(np.imag(radial_stub_admittance(fc_hz, r_i_m, r_mm * 1e-3, alpha_rad, h_m, er_c)) - b_target)

    r_sol = optimize.brentq(residual, bracket[0], bracket[1], xtol=1e-5)
    er_sol = microstrip_er_eff_from_w(alpha_rad * 0.5 * (r_i_mm + r_sol), er, h_mm)
    return float(r_sol), float(er_sol), True


def coupled_er_eff_kirschning_jansen(w_h: float, s_h: float, er: float) -> tuple[float, float]:
    """Permissividades efetivas de modo par e ímpar (Kirschning & Jansen, 1984)."""
    u = max(w_h, 1e-4)
    g = max(s_h, 1e-4)
    er_eff_s = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / u)

    v = (u * (20.0 + g**2)) / (10.0 + g**2) + g * np.exp(-g)
    a_e = (
        1.0
        + (1.0 / 49.0) * np.log((v**4 + (v / 52.0) ** 2) / (v**4 + 0.432))
        + (1.0 / 18.7) * np.log(1.0 + (v / 18.1) ** 3)
    )
    b_e = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff_e = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / v) ** (-a_e * b_e)

    a_o = 0.7287 * (er_eff_s - 0.5 * (er + 1.0)) * (1.0 - np.exp(-0.179 * u))
    b_o = (0.747 * er) / (0.15 + er)
    c_o = b_o - (b_o - 0.207) * np.exp(-0.414 * u)
    d_o = 0.593 + 0.694 * np.exp(-0.562 * u)
    er_eff_o = (0.5 * (er + 1.0) + a_o - er_eff_s) * np.exp(-c_o * (g**d_o)) + er_eff_s
    return float(er_eff_e), float(er_eff_o)


def coupled_microstrip_synthesis(z0e: float, z0o: float, er: float, h_mm: float) -> dict:
    """Síntese de largura W (mm) e espaçamento S (mm) para linhas acopladas (Akhtarzad)."""
    z0e = max(z0e, z0o + 1.0)
    w_se = microstrip_synthesis(z0e / 2.0, er, h_mm)["wh"]
    w_so = microstrip_synthesis(z0o / 2.0, er, h_mm)["wh"]

    cosh_wse = np.cosh(0.5 * np.pi * w_se)
    k_er = 4.0 / (1.0 + er / 2.0) if er <= 6.0 else 1.0

    def eval_w(s_h: float):
        g_p = np.cosh(0.5 * np.pi * s_h)
        h_p = 0.5 * ((g_p + 1.0) * cosh_wse + g_p - 1.0)
        w_h = (1.0 / np.pi) * np.arccosh(max(h_p, 1.0 + 1e-12)) - 0.5 * s_h
        return w_h, g_p, h_p

    def residual(s_h: float) -> float:
        w_h, g_p, h_p = eval_w(s_h)
        arg1 = (2.0 * h_p - g_p - 1.0) / max(g_p - 1.0, 1e-12)
        term1 = (2.0 / np.pi) * np.arccosh(max(arg1, 1.0 + 1e-12))
        term2 = (k_er / np.pi) * np.arccosh(max(1.0 + 2.0 * max(w_h, 1e-6) / s_h, 1.0 + 1e-12))
        return float((term1 + term2) - w_so)

    if residual(1e-4) * residual(15.0) < 0:
        s_h_sol = optimize.brentq(residual, 1e-4, 15.0, xtol=1e-6)
    else:
        res = optimize.minimize_scalar(lambda x: abs(residual(x)), bounds=(1e-4, 15.0), method="bounded")
        s_h_sol = float(res.x)

    w_h_sol, _, _ = eval_w(s_h_sol)
    w_h_sol = max(float(w_h_sol), 1e-3)
    er_e, er_o = coupled_er_eff_kirschning_jansen(w_h_sol, s_h_sol, er)
    er_m = ((np.sqrt(er_e) + np.sqrt(er_o)) / 2.0) ** 2

    return {
        "w_mm": float(w_h_sol * h_mm),
        "s_mm": float(s_h_sol * h_mm),
        "er_eff_e": er_e,
        "er_eff_o": er_o,
        "er_eff_mean": float(er_m),
    }


def get_lowpass_g_values(response_type: str, order: int, ripple_db: float = 0.5) -> tuple[list[float], float]:
    if response_type == "Butterworth":
        return butterworth_g_values(order), 1.0
    if response_type == "Chebyshev Tipo I":
        return chebyshev_g_values(order, ripple_db)
    if response_type == "Bessel":
        return bessel_g_values(order), 1.0
    raise ValueError(f"Resposta não suportada: {response_type}")


def synthesize_microstrip_filter(
    filter_type: str,
    structure: str,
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
    first_element: str = "Série",
    radial_mode: str = "Butterfly (Duplo Simétrico)",
    radial_angle_deg: float = 60.0,
    radial_ri_mm: float = 0.5,
    bp_via_mode: str = "Interdigital (λ/4)",
    notch_mode: str = "Spurline (Fenda na Trilha)",
) -> dict:
    """Motor unificado de síntese planar em microfita para os 4 tipos de filtro."""
    g_list, r_load_norm = get_lowpass_g_values(response_type, order, ripple_db)
    line_z0 = microstrip_synthesis(z0, er, h_mm)
    line_zh = microstrip_synthesis(z_high, er, h_mm)
    line_zl = microstrip_synthesis(z_low, er, h_mm)

    sections = []
    warnings = []
    r_load = z0 * r_load_norm

    # =========================================================================
    # 1. PASSA-BAIXA (LOW-PASS)
    # =========================================================================
    if filter_type == "Passa-Baixa (Low-Pass)":
        start_series = first_element.startswith("Série")
        lg_zh = (C0 / (fc_hz * np.sqrt(line_zh["er_eff"]))) * 1e3
        lg_zl = (C0 / (fc_hz * np.sqrt(line_zl["er_eff"]))) * 1e3

        for idx, g in enumerate(g_list, start=1):
            is_series = (idx % 2 == 1) if start_series else (idx % 2 == 0)
            if is_series:
                theta_rad = (g * z0) / z_high
                theta_deg = np.degrees(theta_rad)
                l_mm = (theta_rad / (2.0 * np.pi)) * lg_zh
                if theta_deg > 45.0:
                    warnings.append(f"Seção {idx} (Indutiva): θ = {theta_deg:.1f}° (> 45°). Considere aumentar Z_alta.")
                sections.append({
                    "Seção": idx, "kind": "series_line", "Elemento": "Linha Série (L)",
                    "g_k": g, "Zc (Ω)": z_high, "ε_eff": line_zh["er_eff"], "θ (°)": theta_deg,
                    "W (mm)": line_zh["w_mm"], "L (mm)": l_mm,
                })
            else:
                if structure == "Impedância em Degraus (Stepped-Impedance)":
                    theta_rad = (g * z_low) / z0
                    theta_deg = np.degrees(theta_rad)
                    l_mm = (theta_rad / (2.0 * np.pi)) * lg_zl
                    if theta_deg > 45.0:
                        warnings.append(f"Seção {idx} (Capacitiva): θ = {theta_deg:.1f}° (> 45°). Considere reduzir Z_baixa.")
                    sections.append({
                        "Seção": idx, "kind": "shunt_step", "Elemento": "Linha Larga (C)",
                        "g_k": g, "Zc (Ω)": z_low, "ε_eff": line_zl["er_eff"], "θ (°)": theta_deg,
                        "W (mm)": line_zl["w_mm"], "L (mm)": l_mm,
                    })
                elif structure == "Tocos em Aberto (Open Stubs)":
                    theta_rad = np.arctan((g * z_low) / z0)
                    theta_deg = np.degrees(theta_rad)
                    l_mm = (theta_rad / (2.0 * np.pi)) * lg_zl
                    sections.append({
                        "Seção": idx, "kind": "open_stub", "Elemento": "Open Stub (C)",
                        "g_k": g, "Zc (Ω)": z_low, "ε_eff": line_zl["er_eff"], "θ (°)": theta_deg,
                        "W (mm)": line_zl["w_mm"], "L (mm)": l_mm,
                    })
                else:
                    is_bfly = radial_mode.startswith("Butterfly")
                    b_target = (g / z0) / (2.0 if is_bfly else 1.0)
                    r_o_mm, er_rad, ok = solve_radial_stub_outer_radius(
                        b_target, fc_hz, radial_ri_mm, radial_angle_deg, er, h_mm
                    )
                    if not ok:
                        warnings.append(f"Seção {idx} (Radial): próxima da ressonância; ajuste α ou r_i.")
                    sections.append({
                        "Seção": idx,
                        "kind": "butterfly_radial_stub" if is_bfly else "radial_stub",
                        "Elemento": "Butterfly Radial (2x)" if is_bfly else "Radial Stub (1x)",
                        "g_k": g, "Zc (Ω)": np.nan, "ε_eff": er_rad, "θ (°)": np.nan,
                        "W (mm)": np.nan, "L (mm)": r_o_mm - radial_ri_mm,
                        "r_i (mm)": radial_ri_mm, "r_o (mm)": r_o_mm, "α (°)": radial_angle_deg,
                    })

        return {
            "filter_type": filter_type, "structure": structure, "filter_class": "lowpass",
            "sections": sections, "line_z0": line_z0, "line_zh": line_zh, "line_zl": line_zl,
            "r_load": r_load, "warnings": warnings, "h_mm": h_mm, "fc_hz": fc_hz,
        }

    # =========================================================================
    # 2. PASSA-ALTA (HIGH-PASS)
    # =========================================================================
    if filter_type == "Passa-Alta (High-Pass)":
        f0_hp = 2.0 * fc_hz  # Frequência central da banda passante distribuída (θ = 90° em 2·fc)

        if structure == "Tocos em Curto (Short-Circuit Stubs)":
            # Tocos em curto shunt (λg/4 em 2·fc => θ=45° em fc) separados por linhas de Z0 (λg/4 em 2·fc)
            lg_z0_f0 = (C0 / (f0_hp * np.sqrt(line_z0["er_eff"]))) * 1e3
            l_conn_mm = lg_z0_f0 / 4.0

            for idx, g in enumerate(g_list, start=1):
                z_stub = z0 / g
                if z_stub < 12.0 or z_stub > 160.0:
                    warnings.append(
                        f"Toco {idx}: Zs = {z_stub:.1f} Ω fora da faixa prática (12–160 Ω)."
                    )
                line_s = microstrip_synthesis(z_stub, er, h_mm)
                l_stub_mm = (C0 / (4.0 * f0_hp * np.sqrt(line_s["er_eff"]))) * 1e3
                sections.append({
                    "Seção": idx, "kind": "short_stub", "Elemento": "Toco em Curto (Via)",
                    "g_k": g, "Zc (Ω)": z_stub, "ε_eff": line_s["er_eff"],
                    "W (mm)": line_s["w_mm"], "L (mm)": l_stub_mm, "Via (mm)": max(0.3, 0.25 * line_s["w_mm"]),
                })
                if idx < order:
                    sections.append({
                        "Seção": idx + 0.5, "kind": "series_line", "Elemento": "Linha Conexão (Z0)",
                        "g_k": np.nan, "Zc (Ω)": z0, "ε_eff": line_z0["er_eff"],
                        "W (mm)": line_z0["w_mm"], "L (mm)": l_conn_mm, "Via (mm)": np.nan,
                    })

        elif structure == "Linhas Acopladas (Coupled Lines)":
            # Seções acopladas com bloqueio DC e banda passante ampla acima de fc (centrada em 2·fc)
            fbw_hp = 0.70
            j_norm = [np.sqrt((np.pi * fbw_hp) / (2.0 * g_list[0]))]
            for k in range(order - 1):
                j_norm.append((np.pi * fbw_hp) / (2.0 * np.sqrt(g_list[k] * g_list[k + 1])))
            j_norm.append(np.sqrt((np.pi * fbw_hp) / (2.0 * g_list[-1] * r_load_norm)))
            r_load = z0

            for idx, z0j in enumerate(j_norm, start=1):
                z0j_eff = min(float(z0j), 0.78)
                z0e = z0 * (1.0 + z0j_eff + z0j_eff**2)
                z0o = z0 * (1.0 - z0j_eff + z0j_eff**2)
                geom = coupled_microstrip_synthesis(z0e, z0o, er, h_mm)
                l_mm = (C0 / (4.0 * f0_hp * np.sqrt(geom["er_eff_mean"]))) * 1e3
                if geom["s_mm"] < 0.12:
                    warnings.append(f"Seção {idx}: espaçamento S = {geom['s_mm']:.3f} mm (< 0.12 mm).")
                sections.append({
                    "Seção": idx, "kind": "coupled_section", "Elemento": "Acoplamento Série (DC-Block)",
                    "Z0·J": z0j_eff, "Z0e (Ω)": z0e, "Z0o (Ω)": z0o,
                    "ε_eff,e": geom["er_eff_e"], "ε_eff,o": geom["er_eff_o"],
                    "W (mm)": geom["w_mm"], "S (mm)": geom["s_mm"], "L (mm)": l_mm,
                })

        else:
            # Terra Defeituoso (DGS) Passa-Alta: gap capacitivo série + fenda DGS indutiva shunt
            wc = 2.0 * np.pi * fc_hz
            start_series = first_element.startswith("Série")
            lg_z0_fc = (C0 / (fc_hz * np.sqrt(line_z0["er_eff"]))) * 1e3

            for idx, g in enumerate(g_list, start=1):
                is_series = (idx % 2 == 1) if start_series else (idx % 2 == 0)
                if is_series:
                    c_val = 1.0 / (g * z0 * wc)
                    # Estimativa geométrica de gap interdigital/série na trilha Z0
                    gap_mm = float(np.clip(0.15 + 0.08 / max(c_val * 1e12, 0.1), 0.12, 0.8))
                    sections.append({
                        "Seção": idx, "kind": "series_cap_gap", "Elemento": "Gap Capacitivo Série",
                        "g_k": g, "C (pF)": c_val * 1e12, "L (nH)": np.nan,
                        "W (mm)": line_z0["w_mm"], "Gap / Fenda (mm)": gap_mm, "L_célula (mm)": max(2.0, 0.08 * lg_z0_fc),
                    })
                else:
                    l_val = z0 / (g * wc)
                    # Fenda DGS no plano de terra sob a linha Z0 (indutância equivalente L)
                    a_dgs = float(np.clip(np.sqrt(max(l_val * 1e9, 0.2)) * 1.4, 1.2, 12.0))
                    sections.append({
                        "Seção": idx, "kind": "shunt_dgs_ind", "Elemento": "Fenda DGS Shunt (L)",
                        "g_k": g, "C (pF)": np.nan, "L (nH)": l_val * 1e9,
                        "W (mm)": line_z0["w_mm"], "Gap / Fenda (mm)": a_dgs, "L_célula (mm)": max(a_dgs + 1.5, 0.1 * lg_z0_fc),
                    })

        return {
            "filter_type": filter_type, "structure": structure, "filter_class": "highpass",
            "sections": sections, "line_z0": line_z0, "line_zh": line_zh, "line_zl": line_zl,
            "r_load": r_load, "warnings": warnings, "h_mm": h_mm, "fc_hz": fc_hz, "f0_hz": f0_hp,
        }

    # =========================================================================
    # 3. PASSA-FAIXA (BAND-PASS)
    # =========================================================================
    if filter_type == "Passa-Faixa (Band-Pass)":
        f0_hz = float(np.sqrt(f1_hz * f2_hz))
        fbw = float((f2_hz - f1_hz) / f0_hz)
        r_load = z0

        if fbw > 0.35:
            warnings.append(f"Banda fracionária FBW = {fbw * 100:.1f}% é larga; espaçamentos S podem ficar muito estreitos.")

        j_norm = [np.sqrt((np.pi * fbw) / (2.0 * g_list[0]))]
        for k in range(order - 1):
            j_norm.append((np.pi * fbw) / (2.0 * np.sqrt(g_list[k] * g_list[k + 1])))
        j_norm.append(np.sqrt((np.pi * fbw) / (2.0 * g_list[-1] * r_load_norm)))

        if structure == "Linhas Acopladas em Paralelo":
            for idx, z0j in enumerate(j_norm, start=1):
                z0e = z0 * (1.0 + z0j + z0j**2)
                z0o = z0 * (1.0 - z0j + z0j**2)
                geom = coupled_microstrip_synthesis(z0e, z0o, er, h_mm)
                l_mm = (C0 / (4.0 * f0_hz * np.sqrt(geom["er_eff_mean"]))) * 1e3
                if geom["s_mm"] < 0.15:
                    warnings.append(f"Seção {idx}: espaçamento S = {geom['s_mm']:.3f} mm (< 0.15 mm).")
                sections.append({
                    "Seção": idx, "kind": "coupled_section", "Z0·J": float(z0j),
                    "Z0e (Ω)": float(z0e), "Z0o (Ω)": float(z0o),
                    "ε_eff,e": geom["er_eff_e"], "ε_eff,o": geom["er_eff_o"],
                    "W (mm)": geom["w_mm"], "S (mm)": geom["s_mm"], "L (mm)": float(l_mm),
                })

        elif structure == "Ressoadores em Grampo (Hairpin)":
            # N ressoadores em U (braços ~λg/4) acoplados por fendas S_{i,i+1}
            qe = g_list[0] / fbw
            for idx, z0j in enumerate(j_norm, start=1):
                z0e = z0 * (1.0 + z0j + z0j**2)
                z0o = z0 * (1.0 - z0j + z0j**2)
                geom = coupled_microstrip_synthesis(z0e, z0o, er, h_mm)
                l_arm = (C0 / (4.0 * f0_hz * np.sqrt(geom["er_eff_mean"]))) * 1e3
                tap_mm = (2.0 * l_arm / np.pi) * np.arcsin(np.clip(np.sqrt(np.pi / (2.0 * max(qe, 1.0))), 0.05, 0.98))
                sections.append({
                    "Seção": idx, "kind": "hairpin_coupled", "Z0·J": float(z0j),
                    "Z0e (Ω)": float(z0e), "Z0o (Ω)": float(z0o),
                    "ε_eff,e": geom["er_eff_e"], "ε_eff,o": geom["er_eff_o"],
                    "W (mm)": geom["w_mm"], "S (mm)": geom["s_mm"],
                    "L_braço (mm)": float(l_arm), "Tap t (mm)": float(tap_mm) if idx in (1, order + 1) else np.nan,
                })

        else:
            # Interdigital (λg/4, vias alternadas) ou Combline (λg/8 + C_L, vias no mesmo lado)
            is_combline = bp_via_mode.startswith("Combline")
            theta0_deg = 45.0 if is_combline else 90.0
            theta0_rad = np.radians(theta0_deg)
            w0_rad = 2.0 * np.pi * f0_hz

            for idx, z0j in enumerate(j_norm, start=1):
                z0e = z0 * (1.0 + z0j + z0j**2)
                z0o = z0 * (1.0 - z0j + z0j**2)
                geom = coupled_microstrip_synthesis(z0e, z0o, er, h_mm)
                lg_mm = (C0 / (f0_hz * np.sqrt(geom["er_eff_mean"]))) * 1e3
                l_res = lg_mm * (theta0_deg / 360.0)
                c_load_pf = (1.0 / (w0_rad * z0 * np.tan(theta0_rad))) * 1e12 if is_combline else 0.0
                sections.append({
                    "Seção": idx,
                    "kind": "combline_section" if is_combline else "interdigital_section",
                    "Z0·J": float(z0j), "Z0e (Ω)": float(z0e), "Z0o (Ω)": float(z0o),
                    "ε_eff,e": geom["er_eff_e"], "ε_eff,o": geom["er_eff_o"],
                    "W (mm)": geom["w_mm"], "S (mm)": geom["s_mm"], "L_res (mm)": float(l_res),
                    "C_carga (pF)": float(c_load_pf) if is_combline else np.nan,
                })

        return {
            "filter_type": filter_type, "structure": structure, "filter_class": "bandpass",
            "sections": sections, "line_z0": line_z0, "line_zh": line_zh, "line_zl": line_zl,
            "r_load": r_load, "f0_hz": f0_hz, "fbw": fbw, "warnings": warnings,
            "h_mm": h_mm, "bp_via_mode": bp_via_mode,
        }

    # =========================================================================
    # 4. REJEITA-FAIXA (BAND-STOP / NOTCH)
    # =========================================================================
    f0_hz = float(np.sqrt(f1_hz * f2_hz))
    fbw = float((f2_hz - f1_hz) / f0_hz)
    w0_rad = 2.0 * np.pi * f0_hz
    bw_rad = 2.0 * np.pi * (f2_hz - f1_hz)
    lg_z0 = (C0 / (f0_hz * np.sqrt(line_z0["er_eff"]))) * 1e3
    l_q_z0 = lg_z0 / 4.0

    if structure == "Tocos em Aberto de λ/4":
        tan_term = np.tan((np.pi * fbw) / 4.0)
        for idx, g in enumerate(g_list, start=1):
            z_stub = z0 / max(g * tan_term, 1e-4)
            if z_stub > 160.0:
                warnings.append(
                    f"Toco {idx}: Zs = {z_stub:.1f} Ω (> 160 Ω). Para rejeição muito estreita, prefira Spurline ou DGS."
                )
            line_s = microstrip_synthesis(z_stub, er, h_mm)
            l_stub_mm = (C0 / (4.0 * f0_hz * np.sqrt(line_s["er_eff"]))) * 1e3
            sections.append({
                "Seção": idx, "kind": "open_stub", "Elemento": "Toco Aberto λ/4",
                "g_k": g, "Zc (Ω)": z_stub, "ε_eff": line_s["er_eff"],
                "W (mm)": line_s["w_mm"], "L (mm)": l_stub_mm,
            })
            if idx < order:
                sections.append({
                    "Seção": idx + 0.5, "kind": "series_line", "Elemento": "Linha Conexão λ/4 (Z0)",
                    "g_k": np.nan, "Zc (Ω)": z0, "ε_eff": line_z0["er_eff"],
                    "W (mm)": line_z0["w_mm"], "L (mm)": l_q_z0,
                })

    elif structure == "Ressoadores em Anel Aberto (Split-Ring / Spurline)":
        is_spur = notch_mode.startswith("Spurline")
        for idx, g in enumerate(g_list, start=1):
            # Ressoador equivalente em série na linha (tanque LC paralelo) ou shunt (LC série)
            l_eq = (g * z0 * bw_rad) / (w0_rad**2)
            c_eq = 1.0 / (g * z0 * bw_rad)
            l_geom = (lg_z0 / 4.0) if is_spur else (lg_z0 / 8.0)  # Lado do anel quadrado ~ λg/8 (perímetro λg/2)
            gap_s = float(np.clip(0.15 + 0.05 / max(fbw, 0.02), 0.15, 0.8))
            sections.append({
                "Seção": idx,
                "kind": "spurline_notch" if is_spur else "srr_notch",
                "Elemento": "Spurline (λg/4)" if is_spur else "Anel Aberto SRR (λg/2)",
                "g_k": g, "L_eq (nH)": l_eq * 1e9, "C_eq (pF)": c_eq * 1e12,
                "W_linha (mm)": line_z0["w_mm"], "L_ress (mm)": l_geom, "Gap S (mm)": gap_s,
            })
            if idx < order:
                sections.append({
                    "Seção": idx + 0.5, "kind": "series_line", "Elemento": "Espaçamento λ/4 (Z0)",
                    "g_k": np.nan, "L_eq (nH)": np.nan, "C_eq (pF)": np.nan,
                    "W_linha (mm)": line_z0["w_mm"], "L_ress (mm)": l_q_z0, "Gap S (mm)": np.nan,
                })

    else:
        # Fendas DGS Ressonantes (Halteres no plano de terra -> tanque LC paralelo em série)
        for idx, g in enumerate(g_list, start=1):
            l_eq = (g * z0 * bw_rad) / (w0_rad**2)
            c_eq = 1.0 / (g * z0 * bw_rad)
            a_head = float(np.clip(np.sqrt(max(l_eq * 1e9, 0.15)) * 1.6, 1.5, 14.0))
            g_slot = float(np.clip(0.2 + 0.1 / max(c_eq * 1e12, 0.1), 0.15, 1.2))
            sections.append({
                "Seção": idx, "kind": "dgs_notch", "Elemento": "Fenda DGS Ressonante",
                "g_k": g, "L_eq (nH)": l_eq * 1e9, "C_eq (pF)": c_eq * 1e12,
                "W_linha (mm)": line_z0["w_mm"], "Lado Haltere a (mm)": a_head, "Fenda g (mm)": g_slot,
                "L (mm)": a_head,
            })
            if idx < order:
                sections.append({
                    "Seção": idx + 0.5, "kind": "series_line", "Elemento": "Espaçamento λ/4 (Z0)",
                    "g_k": np.nan, "L_eq (nH)": np.nan, "C_eq (pF)": np.nan,
                    "W_linha (mm)": line_z0["w_mm"], "Lado Haltere a (mm)": np.nan, "Fenda g (mm)": np.nan,
                    "L (mm)": l_q_z0,
                })

    return {
        "filter_type": filter_type, "structure": structure, "filter_class": "bandstop",
        "sections": sections, "line_z0": line_z0, "line_zh": line_zh, "line_zl": line_zl,
        "r_load": r_load, "f0_hz": f0_hz, "fbw": fbw, "warnings": warnings,
        "h_mm": h_mm, "notch_mode": notch_mode,
    }


def simulate_abcd_response(design: dict, freqs_hz: np.ndarray, z0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula |S21| (dB), |S11| (dB) e fase de S21 (°) via matriz ABCD em cascata."""
    n_pts = len(freqs_hz)
    w = 2.0 * np.pi * freqs_hz
    A = np.ones(n_pts, dtype=complex)
    B = np.zeros(n_pts, dtype=complex)
    C = np.zeros(n_pts, dtype=complex)
    D = np.ones(n_pts, dtype=complex)
    h_m = design["h_mm"] * 1e-3

    for sec in design["sections"]:
        kind = sec["kind"]

        if kind in ("series_line", "shunt_step"):
            zc = sec["Zc (Ω)"] if "Zc (Ω)" in sec and not np.isnan(sec["Zc (Ω)"]) else z0
            er_eff = sec["ε_eff"] if "ε_eff" in sec and not np.isnan(sec["ε_eff"]) else design["line_z0"]["er_eff"]
            l_val = sec.get("L (mm)", sec.get("L_ress (mm)", 5.0))
            bl = (w * np.sqrt(er_eff) / C0) * (l_val * 1e-3)
            a_i, b_i, c_i, d_i = np.cos(bl), 1j * zc * np.sin(bl), 1j * (1.0 / zc) * np.sin(bl), np.cos(bl)

        elif kind == "open_stub":
            zc = sec["Zc (Ω)"]
            bl = (w * np.sqrt(sec["ε_eff"]) / C0) * (sec["L (mm)"] * 1e-3)
            cos_bl = np.where(np.abs(np.cos(bl)) < 1e-12, 1e-12, np.cos(bl))
            y_stub = 1j * (1.0 / zc) * (np.sin(bl) / cos_bl)
            a_i, b_i, c_i, d_i = np.ones(n_pts, complex), np.zeros(n_pts, complex), y_stub, np.ones(n_pts, complex)

        elif kind == "short_stub":
            zc = sec["Zc (Ω)"]
            bl = (w * np.sqrt(sec["ε_eff"]) / C0) * (sec["L (mm)"] * 1e-3)
            sin_bl = np.where(np.abs(np.sin(bl)) < 1e-12, 1e-12, np.sin(bl))
            y_stub = -1j * (1.0 / zc) * (np.cos(bl) / sin_bl)
            a_i, b_i, c_i, d_i = np.ones(n_pts, complex), np.zeros(n_pts, complex), y_stub, np.ones(n_pts, complex)

        elif kind in ("radial_stub", "butterfly_radial_stub"):
            mult = 2.0 if kind == "butterfly_radial_stub" else 1.0
            y_rad = mult * radial_stub_admittance(
                freqs_hz, sec["r_i (mm)"] * 1e-3, sec["r_o (mm)"] * 1e-3,
                np.radians(sec["α (°)"]), h_m, sec["ε_eff"],
            )
            a_i, b_i, c_i, d_i = np.ones(n_pts, complex), np.zeros(n_pts, complex), y_rad, np.ones(n_pts, complex)

        elif kind in ("coupled_section", "hairpin_coupled", "interdigital_section", "combline_section"):
            z0e, z0o = sec["Z0e (Ω)"], sec["Z0o (Ω)"]
            l_mm = sec.get("L (mm)", sec.get("L_braço (mm)", sec.get("L_res (mm)", 10.0)))
            # Combline possui comprimento λ/8 carregado capacitivamente (equivale a λ/4 na banda fundamental)
            scale_l = 2.0 if kind == "combline_section" else 1.0
            th_e = (w * np.sqrt(sec["ε_eff,e"]) / C0) * (l_mm * scale_l * 1e-3)
            th_o = (w * np.sqrt(sec["ε_eff,o"]) / C0) * (l_mm * scale_l * 1e-3)
            sin_e = np.where(np.abs(np.sin(th_e)) < 1e-12, 1e-12, np.sin(th_e))
            sin_o = np.where(np.abs(np.sin(th_o)) < 1e-12, 1e-12, np.sin(th_o))
            z11 = -0.5j * (z0e * (np.cos(th_e) / sin_e) + z0o * (np.cos(th_o) / sin_o))
            z21 = -0.5j * (z0e / sin_e - z0o / sin_o)
            z21 = np.where(np.abs(z21) < 1e-12, 1e-12 + 0j, z21)
            a_i, b_i, c_i, d_i = z11 / z21, (z11**2 - z21**2) / z21, 1.0 / z21, z11 / z21

        elif kind == "series_cap_gap":
            c_f = sec["C (pF)"] * 1e-12
            z_s = 1.0 / (1j * np.maximum(w, 1e-6) * c_f)
            a_i, b_i, c_i, d_i = np.ones(n_pts, complex), z_s, np.zeros(n_pts, complex), np.ones(n_pts, complex)

        elif kind == "shunt_dgs_ind":
            l_h = sec["L (nH)"] * 1e-9
            y_p = 1.0 / (1j * np.maximum(w, 1e-6) * l_h)
            a_i, b_i, c_i, d_i = np.ones(n_pts, complex), np.zeros(n_pts, complex), y_p, np.ones(n_pts, complex)

        elif kind in ("spurline_notch", "srr_notch", "dgs_notch"):
            l_h = sec["L_eq (nH)"] * 1e-9
            c_f = sec["C_eq (pF)"] * 1e-12
            y_tank = 1j * w * c_f + 1.0 / (1j * np.maximum(w, 1e-6) * l_h)
            y_tank = np.where(np.abs(y_tank) < 1e-12, 1e-12 + 0j, y_tank)
            z_tank = 1.0 / y_tank
            a_i, b_i, c_i, d_i = np.ones(n_pts, complex), z_tank, np.zeros(n_pts, complex), np.ones(n_pts, complex)

        A, B, C, D = (
            A * a_i + B * c_i,
            A * b_i + B * d_i,
            C * a_i + D * c_i,
            C * b_i + D * d_i,
        )

    r_l = design["r_load"]
    denom = A * r_l + B + C * z0 * r_l + D * z0
    s21 = (2.0 * np.sqrt(z0 * r_l)) / denom
    s11 = (A * r_l + B - C * z0 * r_l - D * z0) / denom
    return (
        20.0 * np.log10(np.maximum(np.abs(s21), 1e-12)),
        20.0 * np.log10(np.maximum(np.abs(s11), 1e-12)),
        np.degrees(np.unwrap(np.angle(s21))),
    )


def simulate_ideal_lc_filter(
    filter_class: str, response_type: str, order: int, freqs_hz: np.ndarray,
    fc_hz: float | None = None, f1_hz: float | None = None, f2_hz: float | None = None, ripple_db: float = 0.5,
) -> np.ndarray:
    wn = [2.0 * np.pi * f1_hz, 2.0 * np.pi * f2_hz] if filter_class in ("bandpass", "bandstop") else 2.0 * np.pi * fc_hz
    if response_type == "Butterworth":
        b, a = signal.butter(order, wn, btype=filter_class, analog=True)
    elif response_type == "Chebyshev Tipo I":
        b, a = signal.cheby1(order, ripple_db, wn, btype=filter_class, analog=True)
    elif response_type == "Bessel":
        b, a = signal.bessel(order, wn, btype=filter_class, analog=True, norm="mag")
    else:
        raise ValueError("Resposta inválida.")
    _, h = signal.freqs(b, a, worN=2.0 * np.pi * freqs_hz)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def draw_microstrip_layout(design: dict):
    """Renderiza o layout planar 2D em escala real (mm) para todas as 12 estruturas."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    copper, edge, dgs_col, via_col = "#D97706", "#78350F", "#64748B", "#1E293B"

    w0 = design["line_z0"]["w_mm"]
    wh = design["line_zh"]["w_mm"]
    feed_len = max(4.0, 2.2 * w0)
    structure = design["structure"]

    # --- A. Linhas Acopladas em Paralelo (Passa-Faixa ou Passa-Alta) ---
    if structure in ("Linhas Acopladas em Paralelo", "Linhas Acopladas (Coupled Lines)"):
        x, yc = 0.0, 0.0
        ax.add_patch(Rectangle((x, yc - w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        x += feed_len
        ymin, ymax = -w0 / 2, w0 / 2
        for i, sec in enumerate(design["sections"]):
            w, s, l = sec["W (mm)"], sec["S (mm)"], sec["L (mm)"]
            ax.add_patch(Rectangle((x, yc - w / 2), l, w, fc=copper, ec=edge, lw=1))
            yn = yc + w + s
            ax.add_patch(Rectangle((x, yn - w / 2), l, w, fc=copper, ec=edge, lw=1))
            ax.text(x + l / 2, yn + w / 2 + 0.6, f"S{i+1}\nL={l:.1f} S={s:.2f}", ha="center", va="bottom", fontsize=7)
            ymin, ymax = min(ymin, yc - w / 2), max(ymax, yn + w / 2)
            x += l
            yc = yn
        ax.add_patch(Rectangle((x, yc - w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        x += feed_len

    # --- B. Ressoadores em Grampo (Hairpin) ---
    elif structure == "Ressoadores em Grampo (Hairpin)":
        secs = design["sections"]
        n_res = len(secs) - 1
        x = feed_len
        # Alimentação de entrada (tap)
        l_arm0 = secs[0]["L_braço (mm)"]
        w_r0 = secs[0]["W (mm)"]
        tap0 = secs[0]["Tap t (mm)"] if not np.isnan(secs[0]["Tap t (mm)"]) else l_arm0 * 0.3
        ax.add_patch(Rectangle((0, tap0 - w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))

        ymin, ymax = -2.0, l_arm0 + 2.0
        for r in range(n_res):
            sec = secs[min(r, len(secs) - 1)]
            w = sec["W (mm)"]
            l_arm = sec["L_braço (mm)"]
            s_in = max(2.2 * w, 1.5)
            s_gap = secs[r + 1]["S (mm)"] if (r + 1) < len(secs) else 0.5
            flip = (r % 2 == 1)

            # Dois braços verticais + barra de conexão (U normal ou invertido)
            ax.add_patch(Rectangle((x, 0), w, l_arm, fc=copper, ec=edge, lw=1))
            ax.add_patch(Rectangle((x + w + s_in, 0), w, l_arm, fc=copper, ec=edge, lw=1))
            bar_y = (l_arm - w) if flip else 0.0
            ax.add_patch(Rectangle((x, bar_y), 2 * w + s_in, w, fc=copper, ec=edge, lw=1))
            ax.text(x + w + s_in / 2, l_arm + 0.8, f"R{r+1}\nL={l_arm:.1f}", ha="center", va="bottom", fontsize=7.2)

            x += 2 * w + s_in + s_gap
            ymax = max(ymax, l_arm + 2.0)

        x -= s_gap
        ax.add_patch(Rectangle((x, tap0 - w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        x += feed_len

    # --- C. Interdigital e Combline (Com Vias) ---
    elif structure == "Interdigital e Combline":
        secs = design["sections"]
        is_comb = design.get("bp_via_mode", "").startswith("Combline")
        n_res = len(secs) - 1
        x = feed_len
        l0 = secs[0]["L_res (mm)"]
        ax.add_patch(Rectangle((0, l0 * 0.35 - w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        ymin, ymax = -2.0, l0 + 2.5

        for r in range(n_res):
            sec = secs[min(r, len(secs) - 1)]
            w, l_r = sec["W (mm)"], sec["L_res (mm)"]
            s_gap = secs[r + 1]["S (mm)"] if (r + 1) < len(secs) else 0.5
            ax.add_patch(Rectangle((x, 0), w, l_r, fc=copper, ec=edge, lw=1))
            # Via ao terra (alternada em Interdigital; sempre na base em Combline)
            via_y = 0.0 if (is_comb or r % 2 == 0) else l_r
            ax.add_patch(Circle((x + w / 2, via_y), radius=max(0.35, 0.35 * w), fc=via_col, ec="white", lw=0.8, zorder=5))
            if is_comb:
                # Capacitor de carga no topo
                ax.plot([x + w / 2], [l_r + 0.4], marker="s", color="crimson", markersize=5)
            ax.text(x + w / 2, l_r + 1.0, f"R{r+1}", ha="center", va="bottom", fontsize=7.2)
            x += w + s_gap

        x -= s_gap
        ax.add_patch(Rectangle((x, l0 * 0.35 - w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        x += feed_len

    # --- D. Demais Topologias em Linha (Passa-Baixa, Passa-Alta Stub/DGS, Rejeita-Faixa) ---
    else:
        x = 0.0
        y_ext = max(w0, 4.0)
        ax.add_patch(Rectangle((x, -w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        ax.text(x + feed_len / 2, -w0 / 2 - 1.0, f"Z0\nW={w0:.2f}", ha="center", va="top", fontsize=7.2)
        x += feed_len
        stub_i = 0

        for sec in design["sections"]:
            kind = sec["kind"]
            idx = sec["Seção"]

            if kind in ("series_line", "shunt_step"):
                w = sec.get("W (mm)", sec.get("W_linha (mm)", w0))
                l = sec.get("L (mm)", sec.get("L_ress (mm)", 5.0))
                ax.add_patch(Rectangle((x, -w / 2), l, w, fc=copper, ec=edge, lw=1))
                x += l
                y_ext = max(y_ext, w / 2)

            elif kind in ("open_stub", "short_stub"):
                w, l = sec["W (mm)"], sec["L (mm)"]
                d = 1.0 if stub_i % 2 == 0 else -1.0
                stub_i += 1
                base_w = wh if design["filter_class"] == "lowpass" else w0
                ax.add_patch(Rectangle((x, -base_w / 2), w, base_w, fc=copper, ec=edge, lw=0.8))
                y0 = base_w / 2 if d > 0 else -(base_w / 2 + l)
                ax.add_patch(Rectangle((x, y0), w, l, fc=copper, ec=edge, lw=1))
                if kind == "short_stub":
                    vy = (base_w / 2 + l) if d > 0 else -(base_w / 2 + l)
                    ax.add_patch(Circle((x + w / 2, vy), radius=max(0.35, 0.3 * w), fc=via_col, ec="white", lw=0.8, zorder=5))
                tip = (base_w / 2 + l + 0.8) if d > 0 else -(base_w / 2 + l + 0.8)
                ax.text(x + w / 2, tip, f"S{int(idx)}\nL={l:.1f}", ha="center", va="bottom" if d > 0 else "top", fontsize=7)
                x += w
                y_ext = max(y_ext, base_w / 2 + l)

            elif kind in ("radial_stub", "butterfly_radial_stub"):
                ri, ro, alpha = sec["r_i (mm)"], sec["r_o (mm)"], sec["α (°)"]
                neck = max(wh, 0.6)
                ax.add_patch(Rectangle((x, -wh / 2), neck, wh, fc=copper, ec=edge, lw=0.8))
                cx = x + neck / 2
                dirs = [(1.0, 90.0), (-1.0, 270.0)] if kind == "butterfly_radial_stub" else ([(1.0, 90.0)] if stub_i % 2 == 0 else [(-1.0, 270.0)])
                stub_i += 1
                for d, tc in dirs:
                    cy = wh / 2 if d > 0 else -wh / 2
                    ax.add_patch(Wedge((cx, cy), ro, tc - alpha / 2, tc + alpha / 2, width=max(ro - ri, 0.1), fc=copper, ec=edge, lw=1))
                    ax.add_patch(Rectangle((cx - neck / 2, cy if d > 0 else cy - ri), neck, ri, fc=copper, ec=edge, lw=0.8))
                x += neck
                y_ext = max(y_ext, wh / 2 + ro)

            elif kind == "series_cap_gap":
                lc, gap = sec["L_célula (mm)"], sec["Gap / Fenda (mm)"]
                seg = max((lc - gap) / 2, 0.5)
                ax.add_patch(Rectangle((x, -w0 / 2), seg, w0, fc=copper, ec=edge, lw=1))
                ax.add_patch(Rectangle((x + seg + gap, -w0 / 2), seg, w0, fc=copper, ec=edge, lw=1))
                ax.text(x + lc / 2, w0 / 2 + 0.7, f"Gap\n{gap:.2f}mm", ha="center", va="bottom", fontsize=7)
                x += lc

            elif kind in ("shunt_dgs_ind", "dgs_notch"):
                a = sec.get("Lado Haltere a (mm)", sec.get("Gap / Fenda (mm)", 3.0))
                lc = sec.get("L_célula (mm)", a + 2.0)
                # Trilha Z0 superior + fenda DGS (haltere) tracejada no plano de terra
                ax.add_patch(Rectangle((x, -w0 / 2), lc, w0, fc=copper, ec=edge, lw=1, zorder=3))
                cx = x + lc / 2
                ax.add_patch(Rectangle((cx - a / 2, w0 / 2 + 0.4), a, a, fc=dgs_col, ec="#334155", ls="--", alpha=0.45, zorder=2))
                ax.add_patch(Rectangle((cx - a / 2, -(w0 / 2 + 0.4 + a)), a, a, fc=dgs_col, ec="#334155", ls="--", alpha=0.45, zorder=2))
                ax.add_patch(Rectangle((cx - 0.25, -(w0 / 2 + 0.4)), 0.5, w0 + 0.8, fc=dgs_col, ec="#334155", ls="--", alpha=0.5, zorder=2))
                ax.text(cx, w0 / 2 + a + 0.8, f"DGS\na={a:.1f}", ha="center", va="bottom", fontsize=7, color="#334155")
                x += lc
                y_ext = max(y_ext, w0 / 2 + a + 1.0)

            elif kind == "spurline_notch":
                l_s, gap = sec["L_ress (mm)"], sec["Gap S (mm)"]
                ax.add_patch(Rectangle((x, -w0 / 2), l_s + 1.0, w0, fc=copper, ec=edge, lw=1))
                # Fenda L (Spurline) escavada na própria trilha
                ax.add_patch(Rectangle((x + 0.4, 0.0), l_s, max(0.25, w0 * 0.22), fc="#F3F4F6", ec=edge, lw=0.8))
                ax.add_patch(Rectangle((x + 0.4 + l_s - 0.25, 0.0), 0.25, w0 / 2, fc="#F3F4F6", ec=edge, lw=0.8))
                ax.text(x + l_s / 2, w0 / 2 + 0.7, f"Spurline\nL={l_s:.1f}", ha="center", va="bottom", fontsize=7)
                x += l_s + 1.0

            elif kind == "srr_notch":
                l_s, gap = sec["L_ress (mm)"], sec["Gap S (mm)"]
                ax.add_patch(Rectangle((x, -w0 / 2), l_s + 1.0, w0, fc=copper, ec=edge, lw=1))
                # Anel aberto quadrado (SRR) acoplado ao lado da trilha
                y_ring = w0 / 2 + gap
                t_r = max(0.4, w0 * 0.35)
                ax.add_patch(Rectangle((x + 0.5, y_ring), l_s, l_s, fc=copper, ec=edge, lw=1))
                ax.add_patch(Rectangle((x + 0.5 + t_r, y_ring + t_r), max(l_s - 2 * t_r, 0.4), max(l_s - 2 * t_r, 0.4), fc="#F3F4F6", ec=edge, lw=0.8))
                ax.add_patch(Rectangle((x + 0.5 + l_s / 2 - 0.25, y_ring + l_s - t_r - 0.1), 0.5, t_r + 0.2, fc="#F3F4F6", ec="none"))
                ax.text(x + 0.5 + l_s / 2, y_ring + l_s + 0.7, f"SRR\nL={l_s:.1f}", ha="center", va="bottom", fontsize=7)
                x += l_s + 1.0
                y_ext = max(y_ext, y_ring + l_s + 1.0)

        ax.add_patch(Rectangle((x, -w0 / 2), feed_len, w0, fc=copper, ec=edge, lw=1))
        x += feed_len
        ymin, ymax = -y_ext, y_ext

    ax.set_facecolor("#F3F4F6")
    ax.set_aspect("equal", adjustable="datalim")
    pad_x = max(3.0, 0.06 * x)
    pad_y = max(3.5, 0.30 * (ymax - ymin))
    ax.set_xlim(-pad_x, x + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_xlabel("Comprimento X (mm)")
    ax.set_ylabel("Largura Y (mm)")
    ax.set_title(f"Layout Planar 2D — {design['filter_type']} | {structure} (Comprimento ≈ {x:.1f} mm)")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig
