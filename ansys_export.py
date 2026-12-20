import re
import numpy as np

C0 = 299792458.0


def _extract_hfss_geometry(design: dict) -> dict:
    """Extrai retângulos, polígonos, recortes (DGS/Spurline), vias e portas em mm."""
    w0 = design["line_z0"]["w_mm"]
    wh = design["line_zh"]["w_mm"]
    feed_len = max(4.0, 2.2 * w0)
    structure = design["structure"]

    rects = []        # (x, y, dx, dy) na camada superior (z = h)
    polys = []        # lista de [(x, y), ...] na camada superior (z = h)
    copper_cuts = []  # (x, y, dx, dy) subtraídos da trilha superior
    dgs_cuts = []     # (x, y, dx, dy) subtraídos do plano de terra (z = 0)
    vias = []         # (cx, cy, radius) cilindros de z = 0 até z = h

    if structure in ("Linhas Acopladas em Paralelo", "Linhas Acopladas (Coupled Lines)"):
        x, yc = 0.0, 0.0
        port1 = (0.0, yc, w0)
        rects.append((x, yc - w0 / 2.0, feed_len, w0))
        x += feed_len
        ymin, ymax = -w0 / 2.0, w0 / 2.0

        for sec in design["sections"]:
            w, s, l = sec["W (mm)"], sec["S (mm)"], sec["L (mm)"]
            rects.append((x, yc - w / 2.0, l, w))
            yn = yc + w + s
            rects.append((x, yn - w / 2.0, l, w))
            ymin = min(ymin, yc - w / 2.0)
            ymax = max(ymax, yn + w / 2.0)
            x += l
            yc = yn

        rects.append((x, yc - w0 / 2.0, feed_len, w0))
        x += feed_len
        port2 = (x, yc, w0)

    elif structure == "Ressoadores em Grampo (Hairpin)":
        secs = design["sections"]
        n_res = len(secs) - 1
        l_arm0 = secs[0]["L_braço (mm)"]
        tap0 = secs[0]["Tap t (mm)"] if not np.isnan(secs[0]["Tap t (mm)"]) else l_arm0 * 0.3
        port1 = (0.0, tap0, w0)
        rects.append((0.0, tap0 - w0 / 2.0, feed_len, w0))
        x = feed_len
        ymin, ymax = 0.0, l_arm0
        s_gap = 0.5

        for r in range(n_res):
            sec = secs[min(r, len(secs) - 1)]
            w = sec["W (mm)"]
            l_arm = sec["L_braço (mm)"]
            s_in = max(2.2 * w, 1.5)
            s_gap = secs[r + 1]["S (mm)"] if (r + 1) < len(secs) else 0.5
            flip = (r % 2 == 1)

            rects.append((x, 0.0, w, l_arm))
            rects.append((x + w + s_in, 0.0, w, l_arm))
            bar_y = (l_arm - w) if flip else 0.0
            rects.append((x, bar_y, 2.0 * w + s_in, w))
            ymax = max(ymax, l_arm)
            x += 2.0 * w + s_in + s_gap

        x -= s_gap
        rects.append((x, tap0 - w0 / 2.0, feed_len, w0))
        x += feed_len
        port2 = (x, tap0, w0)

    elif structure == "Interdigital e Combline":
        secs = design["sections"]
        is_comb = design.get("bp_via_mode", "").startswith("Combline")
        n_res = len(secs) - 1
        l0 = secs[0]["L_res (mm)"]
        y_tap = l0 * 0.35
        port1 = (0.0, y_tap, w0)
        rects.append((0.0, y_tap - w0 / 2.0, feed_len, w0))
        x = feed_len
        ymin, ymax = 0.0, l0
        s_gap = 0.5

        for r in range(n_res):
            sec = secs[min(r, len(secs) - 1)]
            w, l_r = sec["W (mm)"], sec["L_res (mm)"]
            s_gap = secs[r + 1]["S (mm)"] if (r + 1) < len(secs) else 0.5
            rects.append((x, 0.0, w, l_r))
            via_y = 0.0 if (is_comb or r % 2 == 0) else l_r
            vias.append((x + w / 2.0, via_y, max(0.25, 0.30 * w)))
            ymax = max(ymax, l_r)
            x += w + s_gap

        x -= s_gap
        rects.append((x, y_tap - w0 / 2.0, feed_len, w0))
        x += feed_len
        port2 = (x, y_tap, w0)

    else:
        x = 0.0
        y_ext = max(w0, 4.0)
        port1 = (0.0, 0.0, w0)
        rects.append((x, -w0 / 2.0, feed_len, w0))
        x += feed_len
        stub_i = 0

        for sec in design["sections"]:
            kind = sec["kind"]

            if kind in ("series_line", "shunt_step"):
                w = sec.get("W (mm)", sec.get("W_linha (mm)", w0))
                l = sec.get("L (mm)", sec.get("L_ress (mm)", 5.0))
                rects.append((x, -w / 2.0, l, w))
                x += l
                y_ext = max(y_ext, w / 2.0)

            elif kind in ("open_stub", "short_stub"):
                w, l = sec["W (mm)"], sec["L (mm)"]
                d = 1.0 if stub_i % 2 == 0 else -1.0
                stub_i += 1
                base_w = wh if design["filter_class"] == "lowpass" else w0
                rects.append((x, -base_w / 2.0, w, base_w))
                y0 = base_w / 2.0 if d > 0 else -(base_w / 2.0 + l)
                rects.append((x, y0, w, l))
                if kind == "short_stub":
                    vy = (base_w / 2.0 + l - 0.3) if d > 0 else -(base_w / 2.0 + l - 0.3)
                    vias.append((x + w / 2.0, vy, max(0.25, 0.25 * w)))
                x += w
                y_ext = max(y_ext, base_w / 2.0 + l)

            elif kind in ("radial_stub", "butterfly_radial_stub"):
                ri, ro, alpha = sec["r_i (mm)"], sec["r_o (mm)"], sec["α (°)"]
                neck = max(wh, 0.6)
                rects.append((x, -wh / 2.0, neck, wh))
                cx = x + neck / 2.0
                dirs = (
                    [(1.0, 90.0), (-1.0, 270.0)]
                    if kind == "butterfly_radial_stub"
                    else ([(1.0, 90.0)] if stub_i % 2 == 0 else [(-1.0, 270.0)])
                )
                stub_i += 1
                for d, tc in dirs:
                    cy = wh / 2.0 if d > 0 else -wh / 2.0
                    rects.append((cx - neck / 2.0, cy if d > 0 else cy - ri, neck, ri))
                    angles = np.linspace(np.radians(tc - alpha / 2.0), np.radians(tc + alpha / 2.0), 18)
                    outer_pts = [(cx + ro * np.cos(a), cy + ro * np.sin(a)) for a in angles]
                    inner_pts = [(cx + ri * np.cos(a), cy + ri * np.sin(a)) for a in reversed(angles)]
                    polys.append(outer_pts + inner_pts)
                x += neck
                y_ext = max(y_ext, wh / 2.0 + ro)

            elif kind == "series_cap_gap":
                lc, gap = sec["L_célula (mm)"], sec["Gap / Fenda (mm)"]
                seg = max((lc - gap) / 2.0, 0.5)
                rects.append((x, -w0 / 2.0, seg, w0))
                rects.append((x + seg + gap, -w0 / 2.0, seg, w0))
                x += lc

            elif kind in ("shunt_dgs_ind", "dgs_notch"):
                a = sec.get("Lado Haltere a (mm)", sec.get("Gap / Fenda (mm)", 3.0))
                g_slot = sec.get("Fenda g (mm)", 0.5)
                lc = sec.get("L_célula (mm)", a + 2.0)
                rects.append((x, -w0 / 2.0, lc, w0))
                cx = x + lc / 2.0
                dgs_cuts.append((cx - a / 2.0, w0 / 2.0 + 0.4, a, a))
                dgs_cuts.append((cx - a / 2.0, -(w0 / 2.0 + 0.4 + a), a, a))
                dgs_cuts.append((cx - g_slot / 2.0, -(w0 / 2.0 + 0.4), g_slot, w0 + 0.8))
                x += lc
                y_ext = max(y_ext, w0 / 2.0 + a + 1.0)

            elif kind == "spurline_notch":
                l_s = sec["L_ress (mm)"]
                rects.append((x, -w0 / 2.0, l_s + 1.0, w0))
                copper_cuts.append((x + 0.4, 0.0, l_s, max(0.25, w0 * 0.22)))
                copper_cuts.append((x + 0.4 + l_s - 0.25, 0.0, 0.25, w0 / 2.0 + 0.05))
                x += l_s + 1.0

            elif kind == "srr_notch":
                l_s, gap = sec["L_ress (mm)"], sec["Gap S (mm)"]
                rects.append((x, -w0 / 2.0, l_s + 1.0, w0))
                y_ring = w0 / 2.0 + gap
                t_r = max(0.4, w0 * 0.35)
                rects.append((x + 0.5, y_ring, l_s, l_s))
                copper_cuts.append((x + 0.5 + t_r, y_ring + t_r, max(l_s - 2 * t_r, 0.4), max(l_s - 2 * t_r, 0.4)))
                copper_cuts.append((x + 0.5 + l_s / 2.0 - 0.25, y_ring + l_s - t_r - 0.05, 0.5, t_r + 0.15))
                x += l_s + 1.0
                y_ext = max(y_ext, y_ring + l_s + 1.0)

        rects.append((x, -w0 / 2.0, feed_len, w0))
        x += feed_len
        port2 = (x, 0.0, w0)
        ymin, ymax = -y_ext, y_ext

    return {
        "rects": rects,
        "polys": polys,
        "copper_cuts": copper_cuts,
        "dgs_cuts": dgs_cuts,
        "vias": vias,
        "port1": port1,
        "port2": port2,
        "bbox": (0.0, x, ymin, ymax),
    }


def generate_hfss_script(design: dict, er: float, z0: float, freqs_hz: np.ndarray) -> str:
    """Gera script Python (.py) nativo para Ansys Electronics Desktop (HFSS 3D)."""
    geom = _extract_hfss_geometry(design)
    h_mm = float(design["h_mm"])
    xmin, xmax, ymin, ymax = geom["bbox"]

    margin_y = max(8.0, 5.0 * h_mm)
    sub_x0, sub_dx = xmin, xmax - xmin
    sub_y0, sub_dy = ymin - margin_y, (ymax - ymin) + 2.0 * margin_y
    air_z_top = max(15.0, 10.0 * h_mm)
    air_z_bot = max(5.0, 3.0 * h_mm) if geom["dgs_cuts"] else 0.0

    f_start_ghz = float(freqs_hz[0] / 1e9)
    f_stop_ghz = float(freqs_hz[-1] / 1e9)
    f_ref_hz = design.get("f0_hz", design.get("fc_hz", float(np.median(freqs_hz))))
    f_ref_ghz = float(f_ref_hz / 1e9)

    lines = [
        "# -*- coding: utf-8 -*-",
        "# Script gerado automaticamente para Ansys HFSS (AEDT)",
        f"# Filtro: {design['filter_type']} | Estrutura: {design['structure']}",
        f"# Substrato: er = {er:.4f}, h = {h_mm:.4f} mm | Z0 = {z0:.2f} Ohm",
        "# Como usar: No Ansys Electronics Desktop, acesse Tools -> Run Script...",
        "",
        "import ScriptEnv",
        'ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")',
        "oDesktop.RestoreWindow()",
        "oProject = oDesktop.NewProject()",
        'oProject.InsertDesign("HFSS", "Filtro_Microfita", "DrivenModal", "")',
        'oDesign = oProject.SetActiveDesign("Filtro_Microfita")',
        'oEditor = oDesign.SetActiveEditor("3D Modeler")',
        'oEditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])',
        "",
        "# 1. Material do Substrato",
        "oDefMgr = oProject.GetDefinitionManager()",
        "oDefMgr.AddMaterial([",
        '    "NAME:Substrato_Filtro",',
        '    "CoordinateSystemType:=", "Cartesian",',
        '    "BulkOrSurfaceType:=", 1,',
        '    ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],',
        f'    "permittivity:=", "{er:.4f}",',
        '    "dielectric_loss_tangent:=", "0.002",',
        "])",
        "",
        "# 2. Substrato e Plano de Terra",
        "oEditor.CreateBox([",
        '    "NAME:BoxParameters",',
        f'    "XPosition:=", "{sub_x0:.4f}mm", "YPosition:=", "{sub_y0:.4f}mm", "ZPosition:=", "0mm",',
        f'    "XSize:=", "{sub_dx:.4f}mm", "YSize:=", "{sub_dy:.4f}mm", "ZSize:=", "{h_mm:.4f}mm",',
        '], ["NAME:Attributes", "Name:=", "Substrate", "Flags:=", "", "Color:=", "(143 175 143)", "Transparency:=", 0.4, "MaterialValue:=", "\\"Substrato_Filtro\\"", "SolveInside:=", True])',
        "",
        "oEditor.CreateRectangle([",
        '    "NAME:RectangleParameters", "IsCovered:=", True,',
        f'    "XStart:=", "{sub_x0:.4f}mm", "YStart:=", "{sub_y0:.4f}mm", "ZStart:=", "0mm",',
        f'    "Width:=", "{sub_dx:.4f}mm", "Height:=", "{sub_dy:.4f}mm", "WhichAxis:=", "Z",',
        '], ["NAME:Attributes", "Name:=", "GroundPlane", "Color:=", "(192 192 192)", "Transparency:=", 0.2])',
        "",
        "# 3. Trilhas de Cobre (Camada Superior z = h)",
    ]

    copper_names = []
    for idx, (rx, ry, dx, dy) in enumerate(geom["rects"]):
        name = "CopperTrace" if idx == 0 else f"Trace_{idx}"
        copper_names.append(name)
        lines.append(
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, '
            f'"XStart:=", "{rx:.4f}mm", "YStart:=", "{ry:.4f}mm", "ZStart:=", "{h_mm:.4f}mm", '
            f'"Width:=", "{dx:.4f}mm", "Height:=", "{dy:.4f}mm", "WhichAxis:=", "Z"], '
            f'["NAME:Attributes", "Name:=", "{name}", "Color:=", "(217 119 6)", "Transparency:=", 0])'
        )

    for p_idx, pts in enumerate(geom["polys"]):
        name = f"RadialPoly_{p_idx}"
        copper_names.append(name)
        pts_closed = pts + [pts[0]]
        pts_str = ", ".join(
            f'["NAME:PLPoint", "X:=", "{px:.4f}mm", "Y:=", "{py:.4f}mm", "Z:=", "{h_mm:.4f}mm"]'
            for px, py in pts_closed
        )
        seg_str = ", ".join(
            f'["NAME:PLSegment", "SegmentType:=", "Line", "StartIndex:=", {k}, "NoOfPoints:=", 2]'
            for k in range(len(pts_closed) - 1)
        )
        lines.append(
            f'oEditor.CreatePolyline(["NAME:PolylineParameters", "IsPolylineCovered:=", True, "IsPolylineClosed:=", True, '
            f'["NAME:PolylinePoints", {pts_str}], ["NAME:PolylineSegments", {seg_str}]], '
            f'["NAME:Attributes", "Name:=", "{name}", "Color:=", "(217 119 6)", "Transparency:=", 0])'
        )

    if len(copper_names) > 1:
        sel_str = ",".join(copper_names)
        lines.append(
            f'oEditor.Unite(["NAME:Selections", "Selections:=", "{sel_str}"], '
            f'["NAME:UniteParameters", "KeepOriginals:=", False])'
        )

    if geom["copper_cuts"]:
        cut_names = []
        lines.append("\n# 3b. Recortes na Trilha Superior (Spurline / SRR)")
        for c_idx, (cx, cy, dx, dy) in enumerate(geom["copper_cuts"]):
            cname = f"CopperCut_{c_idx}"
            cut_names.append(cname)
            lines.append(
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, '
                f'"XStart:=", "{cx:.4f}mm", "YStart:=", "{cy:.4f}mm", "ZStart:=", "{h_mm:.4f}mm", '
                f'"Width:=", "{dx:.4f}mm", "Height:=", "{dy:.4f}mm", "WhichAxis:=", "Z"], '
                f'["NAME:Attributes", "Name:=", "{cname}"])'
            )
        lines.append(
            f'oEditor.Subtract(["NAME:Selections", "Blank Parts:=", "CopperTrace", "Tool Parts:=", "{",".join(cut_names)}"], '
            f'["NAME:SubtractParameters", "KeepOriginals:=", False])'
        )

    if geom["dgs_cuts"]:
        dgs_names = []
        lines.append("\n# 3c. Recortes DGS no Plano de Terra (z = 0)")
        for d_idx, (dx0, dy0, dx, dy) in enumerate(geom["dgs_cuts"]):
            dname = f"DGS_Slot_{d_idx}"
            dgs_names.append(dname)
            lines.append(
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, '
                f'"XStart:=", "{dx0:.4f}mm", "YStart:=", "{dy0:.4f}mm", "ZStart:=", "0mm", '
                f'"Width:=", "{dx:.4f}mm", "Height:=", "{dy:.4f}mm", "WhichAxis:=", "Z"], '
                f'["NAME:Attributes", "Name:=", "{dname}"])'
            )
        lines.append(
            f'oEditor.Subtract(["NAME:Selections", "Blank Parts:=", "GroundPlane", "Tool Parts:=", "{",".join(dgs_names)}"], '
            f'["NAME:SubtractParameters", "KeepOriginals:=", False])'
        )

    if geom["vias"]:
        lines.append("\n# 4. Vias Metálicas ao Terra")
        for v_idx, (vx, vy, vr) in enumerate(geom["vias"]):
            lines.append(
                f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "{vx:.4f}mm", "YCenter:=", "{vy:.4f}mm", '
                f'"ZCenter:=", "0mm", "Radius:=", "{vr:.4f}mm", "Height:=", "{h_mm:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "12"], '
                f'["NAME:Attributes", "Name:=", "Via_{v_idx}", "MaterialValue:=", "\\"pec\\"", "SolveInside:=", False])'
            )

    p1x, p1y, p1w = geom["port1"]
    p2x, p2y, p2w = geom["port2"]
    lines.extend([
        "",
        "# 5. Portas Concentradas (Lumped Ports) e Caixa de Radiação",
        f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{p1x:.4f}mm", "YStart:=", "{p1y - p1w/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{p1w:.4f}mm", "Height:=", "{h_mm:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port1_Sheet", "Color:=", "(255 0 0)"])',
        f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{p2x:.4f}mm", "YStart:=", "{p2y - p2w/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{p2w:.4f}mm", "Height:=", "{h_mm:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port2_Sheet", "Color:=", "(255 0 0)"])',
        f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "{sub_x0:.4f}mm", "YPosition:=", "{sub_y0:.4f}mm", "ZPosition:=", "{-air_z_bot:.4f}mm", "XSize:=", "{sub_dx:.4f}mm", "YSize:=", "{sub_dy:.4f}mm", "ZSize:=", "{h_mm + air_z_top + air_z_bot:.4f}mm"], ["NAME:Attributes", "Name:=", "AirBox", "Transparency:=", 0.9, "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True])',
        "",
        "# 6. Condições de Contorno",
        'oBoundary = oDesign.GetModule("BoundarySetup")',
        'oBoundary.AssignPerfectE(["NAME:PerfE_Trace", "Objects:=", ["CopperTrace"], "InfGroundPlane:=", False])',
        'oBoundary.AssignPerfectE(["NAME:PerfE_Gnd", "Objects:=", ["GroundPlane"], "InfGroundPlane:=", False])',
        'oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"]])',
        f'oBoundary.AssignLumpedPort(["NAME:1", "Objects:=", ["Port1_Sheet"], "RenormalizeAllTerminals:=", True, "DoDeembed:=", False, ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True, ["NAME:IntLine", "Start:=", ["{p1x:.4f}mm", "{p1y:.4f}mm", "0mm"], "End:=", ["{p1x:.4f}mm", "{p1y:.4f}mm", "{h_mm:.4f}mm"]], "CharImp:=", "Zpi"]], "FullResistance:=", "{z0:.2f}ohm", "FullReactance:=", "0ohm"])',
        f'oBoundary.AssignLumpedPort(["NAME:2", "Objects:=", ["Port2_Sheet"], "RenormalizeAllTerminals:=", True, "DoDeembed:=", False, ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True, ["NAME:IntLine", "Start:=", ["{p2x:.4f}mm", "{p2y:.4f}mm", "0mm"], "End:=", ["{p2x:.4f}mm", "{p2y:.4f}mm", "{h_mm:.4f}mm"]], "CharImp:=", "Zpi"]], "FullResistance:=", "{z0:.2f}ohm", "FullReactance:=", "0ohm"])',
        "",
        "# 7. Setup de Solução e Varredura em Frequência",
        'oAnalysis = oDesign.GetModule("AnalysisSetup")',
        f'oAnalysis.InsertSetup("HfssDriven", ["NAME:Setup1", "Frequency:=", "{f_ref_ghz:.4f}GHz", "MaxDeltaS:=", 0.02, "MaximumPasses:=", 12, "MinimumPasses:=", 2, "MinimumConvergedPasses:=", 1, "PercentRefinement:=", 30])',
        f'oAnalysis.InsertFrequencySweep("Setup1", ["NAME:Sweep", "IsEnabled:=", True, "RangeType:=", "LinearCount", "RangeStart:=", "{f_start_ghz:.4f}GHz", "RangeEnd:=", "{f_stop_ghz:.4f}GHz", "RangeCount:=", 401, "Type:=", "Interpolating", "SaveFields:=", False])',
        "oEditor.FitAll()",
    ])
    return "\n".join(lines) + "\n"


def generate_ansys_circuit_netlist(design: dict, er: float, z0: float, freqs_hz: np.ndarray) -> str:
    """Gera netlist Nexxim (.cir) para filtros em microfita no Ansys Circuit."""
    h_mm = float(design["h_mm"])
    r_load = float(design["r_load"])
    f_start_ghz = float(freqs_hz[0] / 1e9)
    f_stop_ghz = float(freqs_hz[-1] / 1e9)
    f_ref_hz = design.get("f0_hz", design.get("fc_hz", float(np.median(freqs_hz))))

    lines = [
        f"* Netlist Ansys Circuit (Nexxim) — {design['filter_type']} | {design['structure']}",
        f"* Substrato: er = {er:.4f}, h = {h_mm:.4f} mm | Z0 = {z0:.2f} Ohm | RL = {r_load:.2f} Ohm",
        "* Como usar: No Ansys Electronics Desktop -> File -> Import -> Nexxim Netlist (.cir)",
        "",
        f"P1 n0 0 PORTNUM=1 RZ={z0:.3f}",
    ]

    node_idx = 0
    elem_idx = 1

    for sec in design["sections"]:
        kind = sec["kind"]
        n_in = f"n{node_idx}"

        if kind in ("series_line", "shunt_step"):
            zc = sec["Zc (Ω)"] if "Zc (Ω)" in sec and not np.isnan(sec["Zc (Ω)"]) else z0
            er_eff = sec["ε_eff"] if "ε_eff" in sec and not np.isnan(sec["ε_eff"]) else design["line_z0"]["er_eff"]
            l_mm = sec.get("L (mm)", sec.get("L_ress (mm)", 5.0))
            td_ps = ((l_mm * 1e-3) * np.sqrt(er_eff) / C0) * 1e12
            node_idx += 1
            n_out = f"n{node_idx}"
            lines.append(f"* Secao {sec['Seção']}: W={sec.get('W (mm)', design['line_z0']['w_mm']):.3f}mm, L={l_mm:.3f}mm")
            lines.append(f"T{elem_idx} {n_in} 0 {n_out} 0 Z0={zc:.3f} TD={td_ps:.4f}p")
            elem_idx += 1

        elif kind == "open_stub":
            zc = sec["Zc (Ω)"]
            l_mm = sec["L (mm)"]
            td_ps = ((l_mm * 1e-3) * np.sqrt(sec["ε_eff"]) / C0) * 1e12
            n_open = f"n_open_{elem_idx}"
            lines.append(f"* Open Stub {sec['Seção']}: W={sec['W (mm)']:.3f}mm, L={l_mm:.3f}mm")
            lines.append(f"T{elem_idx} {n_in} 0 {n_open} 0 Z0={zc:.3f} TD={td_ps:.4f}p")
            lines.append(f"Ropen_{elem_idx} {n_open} 0 1e12")
            elem_idx += 1

        elif kind == "short_stub":
            zc = sec["Zc (Ω)"]
            l_mm = sec["L (mm)"]
            td_ps = ((l_mm * 1e-3) * np.sqrt(sec["ε_eff"]) / C0) * 1e12
            lines.append(f"* Short Stub {sec['Seção']}: W={sec['W (mm)']:.3f}mm, L={l_mm:.3f}mm")
            lines.append(f"T{elem_idx} {n_in} 0 0 0 Z0={zc:.3f} TD={td_ps:.4f}p")
            elem_idx += 1

        elif kind in ("radial_stub", "butterfly_radial_stub"):
            c_eq_pf = (sec["g_k"] / (z0 * 2.0 * np.pi * f_ref_hz)) * 1e12
            lines.append(
                f"* Radial/Butterfly Stub {sec['Seção']}: ri={sec['r_i (mm)']:.2f}mm, ro={sec['r_o (mm)']:.2f}mm, alpha={sec['α (°)']:.0f}deg"
            )
            lines.append(f"Crad_{elem_idx} {n_in} 0 {c_eq_pf:.4f}p")
            elem_idx += 1

        elif kind in ("coupled_section", "hairpin_coupled", "interdigital_section", "combline_section"):
            z0j = sec["Z0·J"]
            l_mm = sec.get("L (mm)", sec.get("L_braço (mm)", sec.get("L_res (mm)", 10.0)))
            scale_l = 2.0 if kind == "combline_section" else 1.0
            er_m = ((np.sqrt(sec["ε_eff,e"]) + np.sqrt(sec["ε_eff,o"])) / 2.0) ** 2
            td_ps = ((l_mm * scale_l * 1e-3) * np.sqrt(er_m) / C0) * 1e12
            z_inv = z0 / max(z0j, 1e-4)
            node_idx += 1
            n_out = f"n{node_idx}"
            lines.append(
                f"* Secao Acoplada {sec['Seção']}: Z0e={sec['Z0e (Ω)']:.2f}, Z0o={sec['Z0o (Ω)']:.2f}, "
                f"W={sec['W (mm)']:.3f}mm, S={sec['S (mm)']:.3f}mm, L={l_mm:.3f}mm"
            )
            lines.append(f"Tinv_{elem_idx} {n_in} 0 {n_out} 0 Z0={z_inv:.3f} TD={td_ps:.4f}p")
            elem_idx += 1

        elif kind == "series_cap_gap":
            node_idx += 1
            n_out = f"n{node_idx}"
            lines.append(f"Cgap_{elem_idx} {n_in} {n_out} {sec['C (pF)']:.4f}p")
            elem_idx += 1

        elif kind == "shunt_dgs_ind":
            lines.append(f"Ldgs_{elem_idx} {n_in} 0 {sec['L (nH)']:.4f}n")
            elem_idx += 1

        elif kind in ("spurline_notch", "srr_notch", "dgs_notch"):
            node_idx += 1
            n_out = f"n{node_idx}"
            lines.append(f"* Ressoador Notch {sec['Seção']}: {sec['Elemento']}")
            lines.append(f"Lnotch_{elem_idx} {n_in} {n_out} {sec['L_eq (nH)']:.4f}n")
            lines.append(f"Cnotch_{elem_idx} {n_in} {n_out} {sec['C_eq (pF)']:.4f}p")
            elem_idx += 1

    lines.extend([
        f"P2 n{node_idx} 0 PORTNUM=2 RZ={r_load:.3f}",
        "",
        f".LNA LIN 401 {f_start_ghz:.4f}G {f_stop_ghz:.4f}G",
        ".END",
    ])
    return "\n".join(lines) + "\n"


def generate_touchstone_s2p(
    freqs_hz: np.ndarray,
    s21_db: np.ndarray,
    s11_db: np.ndarray,
    phase_deg: np.ndarray,
    z0: float,
    title: str,
) -> str:
    """Gera arquivo Touchstone (.s2p) compatível com Ansys Circuit (N-Port) e HFSS."""
    lines = [
        f"! Touchstone S2P — {title}",
        f"# GHz S DB R {z0:.2f}",
        "! Freq(GHz)   S11(dB)   Ang11    S21(dB)   Ang21    S12(dB)   Ang12    S22(dB)   Ang22",
    ]
    for f_hz, s21, s11, ph in zip(freqs_hz, s21_db, s11_db, phase_deg):
        ph_w = ((ph + 180.0) % 360.0) - 180.0
        ph11 = ((ph_w - 90.0 + 180.0) % 360.0) - 180.0
        lines.append(
            f"{f_hz / 1e9:10.6f} {s11:9.3f} {ph11:8.2f} {s21:9.3f} {ph_w:8.2f} "
            f"{s21:9.3f} {ph_w:8.2f} {s11:9.3f} {ph11:8.2f}"
        )
    return "\n".join(lines) + "\n"


def _eng_to_spice(val_str: str) -> str:
    """Converte string de engenharia (ex: '4.520 µH', '1.200 pF') para sufixo Nexxim/SPICE."""
    m = re.search(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([fpnµumkMG]?)", val_str)
    if not m:
        return val_str.strip()
    num, pref = m.group(1), m.group(2)
    spice_map = {
        "f": "f", "p": "p", "n": "n", "µ": "u", "u": "u",
        "m": "m", "": "", "k": "k", "M": "meg", "G": "g",
    }
    return f"{num}{spice_map.get(pref, '')}"


def _extract_lc_spice_values(comp: dict) -> tuple[str | None, str | None]:
    """Extrai os valores de L e C em formato SPICE a partir do dicionário do componente."""
    l_raw = comp.get("L_str")
    c_raw = comp.get("C_str")
    val_str = comp.get("Valor Final", comp.get("Valor", ""))

    if l_raw is None and "L =" in val_str:
        m = re.search(r"L\s*=\s*([^|]+)", val_str)
        if m:
            l_raw = m.group(1).strip()
    if c_raw is None and "C =" in val_str:
        m = re.search(r"C\s*=\s*([^|]+)", val_str)
        if m:
            c_raw = m.group(1).strip()

    kind = comp.get("kind", "")
    if kind == "L" and l_raw is None:
        l_raw = val_str
    if kind == "C" and c_raw is None:
        c_raw = val_str

    return (
        _eng_to_spice(l_raw) if l_raw else None,
        _eng_to_spice(c_raw) if c_raw else None,
    )


def generate_lc_ansys_circuit_netlist(
    components: list[dict],
    z0: float,
    r_load: float,
    freqs_hz: np.ndarray,
    filter_type: str,
    response_type: str,
    order: int,
) -> str:
    """Gera netlist Nexxim (.cir) para filtros LC concentrados no Ansys Circuit."""
    f_start_hz = float(freqs_hz[0])
    f_stop_hz = float(freqs_hz[-1])

    lines = [
        f"* Netlist Ansys Circuit (Nexxim) — Filtro LC {filter_type} | {response_type} | Ordem {order}",
        f"* Fonte Z0 = {z0:.3f} Ohm | Carga RL = {r_load:.3f} Ohm",
        "* Como usar: No Ansys Electronics Desktop -> File -> Import -> Nexxim Netlist (.cir)",
        "",
        f"P1 n0 0 PORTNUM=1 RZ={z0:.4f}",
    ]

    node_idx = 0
    for comp in components:
        idx = comp["Estágio"]
        kind = comp["kind"]
        branch = comp["branch_code"]
        l_val, c_val = _extract_lc_spice_values(comp)
        n_in = f"n{node_idx}"

        if branch == "series":
            node_idx += 1
            n_out = f"n{node_idx}"
            if kind == "L":
                lines.append(f"L{idx} {n_in} {n_out} {l_val}")
            elif kind == "C":
                lines.append(f"C{idx} {n_in} {n_out} {c_val}")
            elif kind == "LC_series":
                n_mid = f"n_mid_s{idx}"
                lines.append(f"L{idx} {n_in} {n_mid} {l_val}")
                lines.append(f"C{idx} {n_mid} {n_out} {c_val}")
            elif kind == "LC_parallel":
                lines.append(f"L{idx} {n_in} {n_out} {l_val}")
                lines.append(f"C{idx} {n_in} {n_out} {c_val}")
        else:
            if kind == "C":
                lines.append(f"C{idx} {n_in} 0 {c_val}")
            elif kind == "L":
                lines.append(f"L{idx} {n_in} 0 {l_val}")
            elif kind == "LC_series":
                n_mid = f"n_mid_p{idx}"
                lines.append(f"L{idx} {n_in} {n_mid} {l_val}")
                lines.append(f"C{idx} {n_mid} 0 {c_val}")
            elif kind == "LC_parallel":
                lines.append(f"L{idx} {n_in} 0 {l_val}")
                lines.append(f"C{idx} {n_in} 0 {c_val}")

    lines.extend([
        f"P2 n{node_idx} 0 PORTNUM=2 RZ={r_load:.4f}",
        "",
        f".LNA DEC 200 {f_start_hz:.6e} {f_stop_hz:.6e}",
        ".END",
    ])
    return "\n".join(lines) + "\n"
    
    def _dxf_closed_polyline(layer: str, points: list[tuple[float, float]]) -> list[str]:
    """Cria uma polilinha 2D fechada no padrão DXF R12 (AC1009)."""
    out = [
        "0", "POLYLINE",
        "8", layer,
        "66", "1",
        "70", "1",
    ]
    for px, py in points:
        out.extend([
            "0", "VERTEX",
            "8", layer,
            "10", f"{px:.4f}",
            "20", f"{py:.4f}",
            "30", "0.0",
        ])
    out.extend(["0", "SEQEND", "8", layer])
    return out


def _dxf_rect(layer: str, x: float, y: float, dx: float, dy: float) -> list[str]:
    return _dxf_closed_polyline(layer, [
        (x, y),
        (x + dx, y),
        (x + dx, y + dy),
        (x, y + dy),
    ])


def generate_dxf_layout(design: dict) -> str:
    """
    Gera arquivo DXF R12 (mm) com camadas separadas para CAD, CNC/fotolitografia,
    KiCad, CST, ADS e Ansys HFSS.
    """
    geom = _extract_hfss_geometry(design)
    h_mm = float(design["h_mm"])
    xmin, xmax, ymin, ymax = geom["bbox"]
    margin_y = max(8.0, 5.0 * h_mm)

    layers = [
        ("TOP_COPPER", 30),     # Laranja
        ("COPPER_CUTS", 1),     # Vermelho
        ("GROUND_DGS", 4),      # Ciano
        ("VIAS", 2),            # Amarelo
        ("BOARD_OUTLINE", 3),   # Verde
    ]

    dxf = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$MEASUREMENT", "70", "1",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "TABLES",
        "0", "TABLE",
        "2", "LTYPE",
        "70", "1",
        "0", "LTYPE",
        "2", "CONTINUOUS",
        "70", "0",
        "3", "Solid line",
        "72", "65",
        "73", "0",
        "40", "0.0",
        "0", "ENDTAB",
        "0", "TABLE",
        "2", "LAYER",
        "70", str(len(layers)),
    ]

    for name, color in layers:
        dxf.extend([
            "0", "LAYER",
            "2", name,
            "70", "0",
            "62", str(color),
            "6", "CONTINUOUS",
        ])

    dxf.extend([
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ])

    # Contorno da placa
    dxf.extend(_dxf_rect(
        "BOARD_OUTLINE", xmin, ymin - margin_y, xmax - xmin, (ymax - ymin) + 2.0 * margin_y
    ))

    # Trilhas retangulares e polígonos radiais (camada superior)
    for rx, ry, dx, dy in geom["rects"]:
        dxf.extend(_dxf_rect("TOP_COPPER", rx, ry, dx, dy))
    for pts in geom["polys"]:
        dxf.extend(_dxf_closed_polyline("TOP_COPPER", pts))

    # Recortes na trilha superior (Spurline / SRR)
    for cx, cy, dx, dy in geom["copper_cuts"]:
        dxf.extend(_dxf_rect("COPPER_CUTS", cx, cy, dx, dy))

    # Recortes DGS no plano de terra
    for dx0, dy0, dx, dy in geom["dgs_cuts"]:
        dxf.extend(_dxf_rect("GROUND_DGS", dx0, dy0, dx, dy))

    # Vias metálicas ao terra
    for vx, vy, vr in geom["vias"]:
        dxf.extend([
            "0", "CIRCLE",
            "8", "VIAS",
            "10", f"{vx:.4f}",
            "20", f"{vy:.4f}",
            "30", "0.0",
            "40", f"{vr:.4f}",
        ])

    dxf.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(dxf) + "\n"
    
