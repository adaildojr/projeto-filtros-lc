import matplotlib.pyplot as plt
import schemdraw
import schemdraw.elements as elm

schemdraw.use("matplotlib")


def draw_filter_schematic(components: list[dict], z0: float, r_load: float):
    """Renderiza o esquemático LC apenas com os rótulos dos componentes."""
    d = schemdraw.Drawing(show=False, unit=3.0, fontsize=10)

    # Entrada e resistência da fonte
    d += elm.Dot(open=True).label("Vin", loc="left")
    d += elm.Resistor().right().label("Rs", loc="top")

    for comp in components:
        idx = comp["Estágio"]
        kind = comp["kind"]
        branch = comp["branch_code"]

        if branch == "series":
            if kind == "L":
                d += elm.Inductor2(loops=3).right().label(f"L{idx}", loc="top")
            elif kind == "C":
                d += elm.Capacitor().right().label(f"C{idx}", loc="top")
            elif kind == "LC_series":
                d += elm.Inductor2(loops=3).right().length(2.2).label(f"L{idx}", loc="top")
                d += elm.Capacitor().right().length(2.2).label(f"C{idx}", loc="top")
            elif kind == "LC_parallel":
                d += elm.Dot()
                d.push()
                d += elm.Line().up().length(0.9)
                d += elm.Inductor2(loops=3).right().label(f"L{idx}", loc="top")
                d += elm.Line().down().length(0.9)
                d.pop()
                d += elm.Line().down().length(0.9)
                d += elm.Capacitor().right().label(f"C{idx}", loc="bottom")
                d += elm.Line().up().length(0.9)
                d += elm.Dot()

        else:  # ramo shunt (paralelo ao terra)
            d += elm.Dot()
            d.push()
            if kind == "C":
                d += elm.Capacitor().down().label(f"C{idx}", loc="bottom")
                d += elm.Ground()
            elif kind == "L":
                d += elm.Inductor2(loops=3).down().label(f"L{idx}", loc="bottom")
                d += elm.Ground()
            elif kind == "LC_series":
                d += elm.Inductor2(loops=3).down().length(2.2).label(f"L{idx}", loc="bottom")
                d += elm.Capacitor().down().length(2.2).label(f"C{idx}", loc="bottom")
                d += elm.Ground()
            elif kind == "LC_parallel":
                d += elm.Line().down().length(0.6)
                d += elm.Dot()
                d.push()
                d += elm.Line().left().length(0.8)
                d += elm.Inductor2(loops=3).down().length(2.4).label(f"L{idx}", loc="top")
                d += elm.Line().right().length(0.8)
                d.pop()
                d += elm.Line().right().length(0.8)
                d += elm.Capacitor().down().length(2.4).label(f"C{idx}", loc="bottom")
                d += elm.Line().left().length(0.8)
                d += elm.Dot()
                d += elm.Ground()
            d.pop()
            d += elm.Line().right().length(2.0)

    # Resistência de carga e saída
    d += elm.Dot()
    d.push()
    d += elm.Resistor().down().label("RL", loc="bottom")
    d += elm.Ground()
    d.pop()
    d += elm.Line().right().length(1.2)
    d += elm.Dot(open=True).label("Vout", loc="right")

    schem_obj = d.draw(show=False)
    fig = schem_obj.fig if hasattr(schem_obj, "fig") else schem_obj
    fig.tight_layout()
    return fig
