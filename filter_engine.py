import numpy as np
from scipy import signal


def format_engineering(value: float, unit: str) -> str:
    """Formata valores em unidades de engenharia (f, p, n, µ, m, k, M, G)."""
    prefixes = [
        (1e-15, "f"),
        (1e-12, "p"),
        (1e-9, "n"),
        (1e-6, "µ"),
        (1e-3, "m"),
        (1.0, ""),
        (1e3, "k"),
        (1e6, "M"),
        (1e9, "G"),
    ]
    for factor, prefix in prefixes:
        if abs(value) < factor * 1000 or factor == 1e9:
            return f"{value / factor:.3f} {prefix}{unit}"
    return f"{value:.3e} {unit}"


def scale_time_axis(values: np.ndarray) -> tuple[np.ndarray, str]:
    """Ajusta automaticamente a unidade do atraso de grupo (ps, ns, µs, ms, s)."""
    valid = values[np.isfinite(values) & (values > 0)]
    ref = float(np.median(valid)) if valid.size > 0 else 1.0
    units = [
        (1e-12, "ps"),
        (1e-9, "ns"),
        (1e-6, "µs"),
        (1e-3, "ms"),
        (1.0, "s"),
    ]
    for factor, label in units:
        if ref < factor * 1000 or factor == 1.0:
            return values / factor, label
    return values, "s"


def butterworth_g_values(order: int) -> list[float]:
    """Coeficientes g_k normalizados para Butterworth."""
    return [
        2.0 * np.sin(((2 * k - 1) * np.pi) / (2 * order))
        for k in range(1, order + 1)
    ]


def chebyshev_g_values(order: int, ripple_db: float) -> tuple[list[float], float]:
    """Coeficientes g_k e carga normalizada R_L para Chebyshev Tipo I."""
    beta = np.log(1.0 / np.tanh(ripple_db / 17.37177927613007))
    gamma = np.sinh(beta / (2.0 * order))

    a = [np.sin(((2 * k - 1) * np.pi) / (2 * order)) for k in range(1, order + 1)]
    b = [gamma**2 + np.sin((k * np.pi) / order) ** 2 for k in range(1, order + 1)]

    g = [2.0 * a[0] / gamma]
    for k in range(1, order):
        g.append((4.0 * a[k - 1] * a[k]) / (b[k - 1] * g[k - 1]))

    r_load = 1.0 if order % 2 == 1 else (1.0 / np.tanh(beta / 4.0)) ** 2
    return g, r_load


def bessel_g_values(order: int) -> list[float]:
    """Coeficientes g_k para Bessel normalizado (-3 dB em w=1 rad/s)."""
    _, p, _ = signal.besselap(order, norm="mag")
    B = np.real(np.poly(p))
    B = B / B[-1]

    powers = np.arange(order, -1, -1)
    B_neg = B * ((-1) ** powers)

    N_poly = np.polymul(B, B_neg)
    N_poly[-1] -= 1.0

    roots = np.roots(N_poly)
    lhp_roots = [r for r in roots if r.real < -1e-7]
    imag_roots = sorted(
        [r for r in roots if abs(r.real) <= 1e-7], key=lambda x: x.imag
    )
    selected_roots = lhp_roots + imag_roots[::2]

    F = np.real(np.poly(selected_roots)) * B[0]
    num = B + F
    den = (B - F)[1:]

    g_values = []
    for _ in range(order):
        q, r = np.polydiv(num, den)
        g_values.append(float(q[0]))
        r = np.trim_zeros(np.where(np.abs(r) < 1e-10, 0.0, r), "f")
        num, den = den, r

    return g_values


def _clean_poly(p: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    p = np.real(p)
    p = np.where(np.abs(p) < tol, 0.0, p)
    trimmed = np.trim_zeros(p, "f")
    return trimmed if trimmed.size > 0 else np.array([0.0])


def synthesize_cauer_prototype(
    response_type: str,
    order: int,
    ripple_db: float,
    stopband_db: float,
    cauer_type: str = "Cauer I",
) -> tuple[list[dict], float]:
    """
    Síntese de Darlington com deslocamento de zeros para protótipo passa-baixa
    (Elíptico e Chebyshev Tipo II) nas topologias Cauer I (Pi) e Cauer II (T).
    """
    if response_type == "Elíptico (Cauer)":
        z, p, k = signal.ellipap(order, ripple_db, stopband_db)
    elif response_type == "Chebyshev Tipo II":
        z, p, k = signal.cheb2ap(order, stopband_db)
    else:
        raise ValueError("Resposta sem zeros de transmissão finitos.")

    E = np.real(np.poly(p))
    P = np.real(np.poly(z)) * k

    # Equação de Feldtkeller: F(s)F(-s) = E(s)E(-s) - P(s)P(-s)
    E_neg = E * ((-1) ** np.arange(len(E) - 1, -1, -1))
    P_neg = P * ((-1) ** np.arange(len(P) - 1, -1, -1))
    EE = np.polymul(E, E_neg)
    PP = np.polymul(P, P_neg)
    if len(PP) < len(EE):
        PP = np.pad(PP, (len(EE) - len(PP), 0))
    FF = EE - PP

    roots = np.roots(FF)
    lhp = [r for r in roots if r.real < -1e-6]
    jw = sorted([r for r in roots if abs(r.real) <= 1e-6], key=lambda x: x.imag)
    selected = lhp + jw[::2]

    F = np.real(np.poly(selected))
    F = F * (E[0] / F[0])

    # Cauer I trabalha com Y_in(s) (shunt-first); Cauer II com Z_in(s) (série-first)
    num = _clean_poly(E + F)
    den = _clean_poly(E - F)

    omegas = sorted([abs(zi.imag) for zi in z if zi.imag > 1e-6])
    proto_elements = []

    for w_i in omegas:
        # Remoção parcial de polo no infinito para criar zero em j*w_i
        val = np.polyval(num, 1j * w_i) / np.polyval(den, 1j * w_i)
        g_part = float(np.real(val / (1j * w_i)))
        proto_elements.append({"role": "single", "g": g_part})

        num1 = _clean_poly(np.polysub(num, np.polymul([g_part, 0.0], den)))
        num1_red, _ = np.polydiv(num1, [1.0, 0.0, w_i**2])
        num1_red = _clean_poly(num1_red)

        # Extração do tanque ressonante LC em w_i
        a_i = float(
            np.real(
                np.polyval(den, 1j * w_i)
                / (1j * w_i * np.polyval(num1_red, 1j * w_i))
            )
        )
        proto_elements.append({"role": "tank", "a": a_i, "w": w_i})

        den_new = _clean_poly(np.polysub(den, np.polymul([a_i, 0.0], num1_red)))
        den2, _ = np.polydiv(den_new, [1.0, 0.0, w_i**2])
        num, den = num1_red, _clean_poly(den2)

    # Elemento final (polo no infinito restante)
    if len(num) > len(den):
        q, r = np.polydiv(num, den)
        g_last = float(np.real(q[0]))
        proto_elements.append({"role": "single", "g": g_last})
        r = _clean_poly(r)
        ratio = float(np.real(r[0] / den[0])) if r.size > 0 and abs(den[0]) > 1e-12 else 1.0
    else:
        ratio = float(np.real(num[0] / den[0])) if abs(den[0]) > 1e-12 else 1.0

    # Em Cauer I (Y_in), ratio = G_L = 1/R_L; em Cauer II (Z_in), ratio = R_L
    r_load_norm = (1.0 / ratio) if (cauer_type == "Cauer I" and abs(ratio) > 1e-12) else ratio
    return proto_elements, abs(r_load_norm)


def synthesize_lc(
    filter_type: str,
    response_type: str,
    order: int,
    z0: float,
    f1: float,
    f2: float | None = None,
    ripple_db: float = 0.5,
    stopband_db: float = 40.0,
    first_element: str = "Série",
    cauer_type: str = "Cauer I",
) -> dict:
    """Retorna g_k (função), valores sem frequência (ω=1) e valores finais."""
    w1 = 2.0 * np.pi * f1
    w2 = 2.0 * np.pi * f2 if f2 else None

    # --- Ramo com zeros de transmissão finitos (Elíptico e Chebyshev Tipo II) ---
    if response_type in ["Elíptico (Cauer)", "Chebyshev Tipo II"]:
        if filter_type not in ["Passa-Baixa", "Passa-Alta"]:
            return {
                "components": [],
                "r_load": z0,
                "note": (
                    f"A síntese LC exata de {response_type} ({cauer_type}) está disponível "
                    "para Passa-Baixa e Passa-Alta. Para Passa-Faixa/Rejeita-Faixa, a curva "
                    "de resposta em frequência abaixo permanece exata."
                ),
            }

        proto_elements, r_load_norm = synthesize_cauer_prototype(
            response_type, order, ripple_db, stopband_db, cauer_type
        )
        components = []
        for idx, elem in enumerate(proto_elements, start=1):
            if cauer_type == "Cauer I":
                # Shunt-first: elementos simples em shunt, tanques LC paralelo em série
                if elem["role"] == "single":
                    g = elem["g"]
                    if filter_type == "Passa-Baixa":
                        val_nf = g / z0
                        components.append({
                            "Estágio": idx, "Componente": f"C{idx}", "Ramo": "Shunt",
                            "g_k (Função)": f"{g:.4f}",
                            "Sem Frequência (ω=1)": format_engineering(val_nf, "F"),
                            "Valor Final": format_engineering(val_nf / w1, "F"),
                            "branch_code": "shunt", "kind": "C",
                        })
                    else:  # Passa-Alta
                        val_nf = z0 / g
                        components.append({
                            "Estágio": idx, "Componente": f"L{idx}", "Ramo": "Shunt",
                            "g_k (Função)": f"{g:.4f}",
                            "Sem Frequência (ω=1)": format_engineering(val_nf, "H"),
                            "Valor Final": format_engineering(val_nf / w1, "H"),
                            "branch_code": "shunt", "kind": "L",
                        })
                else:  # Tanque paralelo no ramo série
                    a_i, w_i = elem["a"], elem["w"]
                    l_proto = a_i / (w_i**2)
                    c_proto = 1.0 / a_i
                    if filter_type == "Passa-Baixa":
                        L_nf, C_nf = l_proto * z0, c_proto / z0
                        L_fin, C_fin = L_nf / w1, C_nf / w1
                    else:  # Passa-Alta: L -> C = 1/(L*w1), C -> L = 1/(C*w1)
                        C_nf, L_nf = 1.0 / (l_proto * z0), z0 / c_proto
                        C_fin, L_fin = C_nf / w1, L_nf / w1
                    components.append({
                        "Estágio": idx, "Componente": f"L{idx}, C{idx} (Paralelo)", "Ramo": "Série",
                        "g_k (Função)": f"L={l_proto:.4f} | C={c_proto:.4f}",
                        "Sem Frequência (ω=1)": f"L = {format_engineering(L_nf, 'H')} | C = {format_engineering(C_nf, 'F')}",
                        "Valor Final": f"L = {format_engineering(L_fin, 'H')} | C = {format_engineering(C_fin, 'F')}",
                        "branch_code": "series", "kind": "LC_parallel",
                    })
            else:
                # Cauer II (Série-first): elementos simples em série, tanques LC série em shunt
                if elem["role"] == "single":
                    g = elem["g"]
                    if filter_type == "Passa-Baixa":
                        val_nf = g * z0
                        components.append({
                            "Estágio": idx, "Componente": f"L{idx}", "Ramo": "Série",
                            "g_k (Função)": f"{g:.4f}",
                            "Sem Frequência (ω=1)": format_engineering(val_nf, "H"),
                            "Valor Final": format_engineering(val_nf / w1, "H"),
                            "branch_code": "series", "kind": "L",
                        })
                    else:  # Passa-Alta
                        val_nf = 1.0 / (g * z0)
                        components.append({
                            "Estágio": idx, "Componente": f"C{idx}", "Ramo": "Série",
                            "g_k (Função)": f"{g:.4f}",
                            "Sem Frequência (ω=1)": format_engineering(val_nf, "F"),
                            "Valor Final": format_engineering(val_nf / w1, "F"),
                            "branch_code": "series", "kind": "C",
                        })
                else:  # Tanque série no ramo shunt
                    a_i, w_i = elem["a"], elem["w"]
                    c_proto = a_i / (w_i**2)
                    l_proto = 1.0 / a_i
                    if filter_type == "Passa-Baixa":
                        L_nf, C_nf = l_proto * z0, c_proto / z0
                        L_fin, C_fin = L_nf / w1, C_nf / w1
                    else:  # Passa-Alta
                        C_nf, L_nf = 1.0 / (l_proto * z0), z0 / c_proto
                        C_fin, L_fin = C_nf / w1, L_nf / w1
                    components.append({
                        "Estágio": idx, "Componente": f"L{idx}, C{idx} (Série)", "Ramo": "Shunt",
                        "g_k (Função)": f"L={l_proto:.4f} | C={c_proto:.4f}",
                        "Sem Frequência (ω=1)": f"L = {format_engineering(L_nf, 'H')} | C = {format_engineering(C_nf, 'F')}",
                        "Valor Final": f"L = {format_engineering(L_fin, 'H')} | C = {format_engineering(C_fin, 'F')}",
                        "branch_code": "shunt", "kind": "LC_series",
                    })

        return {"components": components, "r_load": z0 * r_load_norm, "note": None}

    # --- Ramo All-Pole (Butterworth, Chebyshev Tipo I, Bessel) ---
    r_load_norm = 1.0
    if response_type == "Butterworth":
        g_list = butterworth_g_values(order)
    elif response_type == "Chebyshev Tipo I":
        g_list, r_load_norm = chebyshev_g_values(order, ripple_db)
    elif response_type == "Bessel":
        g_list = bessel_g_values(order)
    else:
        raise ValueError("Tipo de resposta inválido.")

    start_series = first_element.startswith("Série")
    components = []

    for idx, g in enumerate(g_list, start=1):
        is_series = (idx % 2 == 1) if start_series else (idx % 2 == 0)
        branch_code = "series" if is_series else "shunt"
        branch = "Série" if is_series else "Shunt"
        g_str = f"{g:.4f}"

        if filter_type == "Passa-Baixa":
            if is_series:
                L_nf = g * z0
                components.append({
                    "Estágio": idx, "Componente": f"L{idx}", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": format_engineering(L_nf, "H"),
                    "Valor Final": format_engineering(L_nf / w1, "H"),
                    "branch_code": branch_code, "kind": "L",
                })
            else:
                C_nf = g / z0
                components.append({
                    "Estágio": idx, "Componente": f"C{idx}", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": format_engineering(C_nf, "F"),
                    "Valor Final": format_engineering(C_nf / w1, "F"),
                    "branch_code": branch_code, "kind": "C",
                })

        elif filter_type == "Passa-Alta":
            if is_series:
                C_nf = 1.0 / (g * z0)
                components.append({
                    "Estágio": idx, "Componente": f"C{idx}", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": format_engineering(C_nf, "F"),
                    "Valor Final": format_engineering(C_nf / w1, "F"),
                    "branch_code": branch_code, "kind": "C",
                })
            else:
                L_nf = z0 / g
                components.append({
                    "Estágio": idx, "Componente": f"L{idx}", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": format_engineering(L_nf, "H"),
                    "Valor Final": format_engineering(L_nf / w1, "H"),
                    "branch_code": branch_code, "kind": "L",
                })

        elif filter_type == "Passa-Faixa":
            bw = w2 - w1
            w0 = np.sqrt(w1 * w2)
            if is_series:
                L_nf, C_nf = g * z0, 1.0 / (g * z0)
                L_fin, C_fin = (g * z0) / bw, bw / (g * z0 * w0**2)
                components.append({
                    "Estágio": idx, "Componente": f"L{idx}, C{idx} (Série)", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": f"L = {format_engineering(L_nf, 'H')} | C = {format_engineering(C_nf, 'F')}",
                    "Valor Final": f"L = {format_engineering(L_fin, 'H')} | C = {format_engineering(C_fin, 'F')}",
                    "branch_code": branch_code, "kind": "LC_series",
                })
            else:
                C_nf, L_nf = g / z0, z0 / g
                C_fin, L_fin = g / (z0 * bw), (z0 * bw) / (g * w0**2)
                components.append({
                    "Estágio": idx, "Componente": f"L{idx}, C{idx} (Paralelo)", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": f"L = {format_engineering(L_nf, 'H')} | C = {format_engineering(C_nf, 'F')}",
                    "Valor Final": f"L = {format_engineering(L_fin, 'H')} | C = {format_engineering(C_fin, 'F')}",
                    "branch_code": branch_code, "kind": "LC_parallel",
                })

        elif filter_type == "Rejeita-Faixa":
            bw = w2 - w1
            w0 = np.sqrt(w1 * w2)
            if is_series:
                C_nf, L_nf = 1.0 / (g * z0), g * z0
                C_fin, L_fin = 1.0 / (g * z0 * bw), (g * z0 * bw) / (w0**2)
                components.append({
                    "Estágio": idx, "Componente": f"L{idx}, C{idx} (Paralelo)", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": f"L = {format_engineering(L_nf, 'H')} | C = {format_engineering(C_nf, 'F')}",
                    "Valor Final": f"L = {format_engineering(L_fin, 'H')} | C = {format_engineering(C_fin, 'F')}",
                    "branch_code": branch_code, "kind": "LC_parallel",
                })
            else:
                L_nf, C_nf = z0 / g, g / z0
                L_fin, C_fin = z0 / (g * bw), (g * bw) / (z0 * w0**2)
                components.append({
                    "Estágio": idx, "Componente": f"L{idx}, C{idx} (Série)", "Ramo": branch,
                    "g_k (Função)": g_str,
                    "Sem Frequência (ω=1)": f"L = {format_engineering(L_nf, 'H')} | C = {format_engineering(C_nf, 'F')}",
                    "Valor Final": f"L = {format_engineering(L_fin, 'H')} | C = {format_engineering(C_fin, 'F')}",
                    "branch_code": branch_code, "kind": "LC_series",
                })

    return {"components": components, "r_load": z0 * r_load_norm, "note": None}


def compute_bode(
    filter_type: str,
    response_type: str,
    order: int,
    f1: float,
    f2: float | None = None,
    ripple_db: float = 0.5,
    stopband_db: float = 40.0,
    decades: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (freqs, mag_db, phase_deg, group_delay_s)."""
    btype_map = {
        "Passa-Baixa": "lowpass",
        "Passa-Alta": "highpass",
        "Passa-Faixa": "bandpass",
        "Rejeita-Faixa": "bandstop",
    }
    btype = btype_map[filter_type]
    wn = 2 * np.pi * f1 if f2 is None else [2 * np.pi * f1, 2 * np.pi * f2]

    if response_type == "Butterworth":
        b, a = signal.butter(order, wn, btype=btype, analog=True)
    elif response_type == "Chebyshev Tipo I":
        b, a = signal.cheby1(order, ripple_db, wn, btype=btype, analog=True)
    elif response_type == "Chebyshev Tipo II":
        b, a = signal.cheby2(order, stopband_db, wn, btype=btype, analog=True)
    elif response_type == "Bessel":
        b, a = signal.bessel(order, wn, btype=btype, analog=True, norm="mag")
    elif response_type == "Elíptico (Cauer)":
        b, a = signal.ellip(order, ripple_db, stopband_db, wn, btype=btype, analog=True)
    else:
        raise ValueError("Resposta inválida.")

    f_center = f1 if f2 is None else np.sqrt(f1 * f2)
    f_min = max(f_center / (10**decades), 1e-3)
    f_max = f_center * (10**decades)
    freqs = np.logspace(np.log10(f_min), np.log10(f_max), 1500)
    w = 2 * np.pi * freqs
    _, h = signal.freqs(b, a, worN=w)

    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_rad = np.unwrap(np.angle(h))
    phase_deg = np.degrees(phase_rad)
    group_delay_s = -np.gradient(phase_rad, w)

    return freqs, mag_db, phase_deg, group_delay_s
