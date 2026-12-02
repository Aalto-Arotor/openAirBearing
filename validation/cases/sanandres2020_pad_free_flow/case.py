"""Free-discharge flow through four porous carbon-graphite journal pads."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import legend, overlay, show

TITLE = "San Andrés 2020, Tilting-pad journal, free flow"
SOURCE = (
    "L. San Andres, R. Bolen, Experiments on a tilting pad, porous carbon graphite "
    "gas bearing: static load and force coefficients, Technical Report "
    "TRC-B&C-03-2020, Texas A&M University Turbomachinery Laboratory, 2020, "
    "Appendix A; the same data in R. Bolen, MSc thesis, Texas A&M University, "
    "2020, hdl:1969.1/192687"
)
KIND = "measurement"
JOURNAL = "Report, Texas A&M University"
MATERIAL = "carbon graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Pad radius, arc, length", "50.4 mm, 74°, 76.2 mm", "Table 1, p. 17", ""),
    ("Face area", "4.960e-3 m² (rounded to 0.005 m²)", "p. 90", ""),
    (
        "Porous layer thickness",
        "8.33 mm, equivalent of 5.08 to 15.24 mm",
        "pp. 88 and 89",
        "",
    ),
    (
        "Permeability",
        "3.7e-15 m², fitted by the reference to the free flows",
        "Eq. A-2, p. 90",
        "",
    ),
    ("Gas", "air, 21.1 °C, 1.79e-5 Pa·s", "pp. 88 and 90", ""),
    ("Ambient pressure", "101.3 kPa", "p. 90", ""),
    ("Supply pressure", "3.7, 5.1 and 6.4 bar absolute", "Table A-2, p. 90", ""),
    (
        "Supply pressure at the back of the layer",
        "the gauge reading",
        "not given",
        "assumed",
    ),
    ("Accuracy of the flow", "±0.5 L/min", "Table A-1, p. 88", ""),
    ("Accuracy of the pressure", "±0.14 bar", "Table A-1, p. 88", ""),
    (
        "Reference measurement",
        "free flow tabulated, four pads",
        "Table A-2, p. 90",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
PAD_RADIUS = 50.4e-3  # Table 1, p. 17
PAD_ARC = np.deg2rad(74.0)  # Table 1, p. 17
PAD_LENGTH = 76.2e-3  # Table 1, p. 17
AREA = PAD_RADIUS * PAD_ARC * PAD_LENGTH
POROUS = core.Porous(kappa=3.7e-15, hp=8.33e-3)  # pp. 89-90
PA = 101.3e3  # p. 90
GAS = core.AIR.at(T=294.25, mu0=1.79e-5)  # 21.1 °C (p. 88), viscosity p. 90
# Measurement error of the instruments, Table A-1 of the reference (p. 88), repeated
# with every value of Table A-2 (p. 90): flowmeter Aalborg GFM37 ±0.5 L/min,
# Bourdon pressure gauge ±0.14 bar.
FLOW_ACCURACY = 0.5  # L/min
PRESSURE_ACCURACY = 0.14  # bar
VERDICTS = {
    "fitted": "Permeability fitted by the reference to these same flows.",
}


def comparisons() -> list:
    d = load_columns(DATA / "free_flow.csv")
    model = [POROUS.free_flow(AREA, ps * 1e5, PA, GAS) * 6e4 for ps in d["ps_bara"]]
    return [
        Comparison(
            "free-discharge flow per pad", "L/min", "supply pressure [bar abs]",
            d["ps_bara"], d["q_slpm"], model, tolerance=0.08,
            extra={"uncertainty": FLOW_ACCURACY},
            verdict=VERDICTS["fitted"],
            where="Table A-2, p. 90 (tabulated)",
        )
    ]  # fmt: skip


def figure(comparisons):
    flow = comparisons[0]
    fig, ax = plt.subplots(figsize=(5.4, 4.0), constrained_layout=True)
    overlay(ax, [flow], model=False)
    ax.plot([], [], " ", label=f"accuracy of the pressure ±{PRESSURE_ACCURACY:g} bar")
    ps = np.linspace(flow.x.min() - 0.4, flow.x.max() + 0.4, 50)
    ax.plot(
        ps, [POROUS.free_flow(AREA, p * 1e5, PA, GAS) * 6e4 for p in ps],
        color="blue", lw=1.5,
    )  # fmt: skip
    ax.set_xlabel("Supply pressure [bar abs]", fontsize=9)
    ax.set_ylabel("Flow [L/min]", fontsize=9)
    ax.set_ylim(bottom=0.0)
    legend(
        fig,
        ax,
        [
            ("reference measurement", "present solution"),
            (f"accuracy of the reference ±{FLOW_ACCURACY:g} {flow.unit}", None),
            (f"accuracy of the pressure ±{PRESSURE_ACCURACY:g} bar", None),
        ],
        fontsize=8,
    )
    return {"Table A-2 of the reference: free flow of the four pads.": fig}


if __name__ == "__main__":
    show(comparisons, figure)
