"""Detach thresholds and tissue numbers per organ class. Every number carries its status.

Sources (strawberry; the numbers in brackets are those of our literature notes):
  [18] Rajendran 2022, peduncle gripping and cutting force        [21] Yamamoto 2014 JARQ 48(3), pull tests on Benihoppe
  [22] US PP30491, Redstart                                      [24] Tsubota 2022 JSAMFE 84(4), petiole stiffness and base peeling
Ranges are (low, nominal, high). A reset draws uniformly between low and high, or uses the nominal value.

Detach rule (organ_view.py), evaluated at every physics step at the attachment:
  F      = sqrt(max(tension, 0)^2 + shear^2)              push towards the plant does not count
  F_lim  = f_pull * (1 - (1 - bend_ratio) * min(bend / bend_full, 1))
  u^2    = (F / F_lim)^2 + (M_bend / m_peel)^2            the organ comes off when u >= 1 for HOLD_STEPS steps
"""
from __future__ import annotations

from dataclasses import dataclass, field

INF = float("inf")
HOLD_STEPS = 2


@dataclass(frozen=True)
class R:
    """Range with provenance."""

    lo: float
    nom: float
    hi: float
    status: str                                    # SOURCED | ASSUMED
    note: str = ""


@dataclass(frozen=True)
class OrganParams:
    f_pull: R                                      # N, straight pull along the stalk
    m_peel: R                                      # N m, bending moment at the attachment that peels it off
    bend_ratio: R                                  # remaining pull strength when the attachment is fully bent
    f_cut: R                                       # N, blade force needed to cut the stalk
    bend_full: float = 1.571                       # rad, bend at which bend_ratio is reached
    E: float = 200e6                               # Pa, Young's modulus of the stalk
    E_note: str = "ASSUMED"
    k_root: float = 1.5                            # N m/rad, stiffness of the attachment itself (base sheath)
    d_ref: float | None = None                     # m, f_pull and f_cut scale with (stalk diameter / d_ref)
    detach_at: str = "base"                        # base | end | cut: where along the stalk path the organ separates
    m_yield: R | None = None                       # N m, bending moment above which the stalk stays bent (metal wire); None = purely elastic
    beta: float = 0.08                             # s, joint damping = beta * stiffness (ASSUMED, a pushed truss settles in 2 to 3 s)


NONE = R(INF, INF, INF, "ASSUMED", "not used for this organ")
_CUT = R(4.1, 6.0, 7.2, "SOURCED", "[18] strawberry peduncle, mean cutting force 4.1 to 7.2 N")
_CUT_P = R(4.1, 6.0, 7.2, "ASSUMED", "peduncle values of [18] used for this organ")
_ONE = R(1.0, 1.0, 1.0, "ASSUMED", "bending enters through m_peel")

PARAMS: dict[str, OrganParams] = {
    "old_leaf": OrganParams(
        f_pull=R(5.0, 8.0, 12.0, "ASSUMED", "no measurement found; the base of old leaves is already partly separated [24]"),
        m_peel=R(0.022, 0.036, 0.050, "SOURCED", "[24] onset moment 4.3 N mm/mm2 x petiole section = 0.036 N m (Tochiotome, not specifically old leaves); spread ASSUMED"),
        bend_ratio=_ONE, f_cut=_CUT_P, E=297e6, E_note="SOURCED [24] third and older leaves 297 MPa", k_root=1.2),
    "leaf": OrganParams(
        f_pull=R(18.0, 25.0, 35.0, "ASSUMED", "petiole section 8 mm2 at about 3 MPa"),
        m_peel=R(0.045, 0.060, 0.090, "ASSUMED", "complete peeling, above the onset of 0.036 N m [24]"),
        bend_ratio=_ONE, f_cut=_CUT_P, E=297e6, E_note="SOURCED [24] 194 (second leaf) to 297 MPa", k_root=2.0),
    "runner": OrganParams(
        f_pull=R(10.0, 16.0, 24.0, "ASSUMED", "no measurement found; stolon 2 to 3 mm, between pedicel and petiole"),
        m_peel=R(0.030, 0.045, 0.065, "ASSUMED", "no measurement found"),
        bend_ratio=_ONE, f_cut=_CUT_P, E=150e6, E_note="ASSUMED", k_root=1.0),
    "peduncle": OrganParams(
        f_pull=R(18.0, 26.0, 36.0, "ASSUMED", "whole truss at the crown, no measurement found"),
        m_peel=R(0.060, 0.090, 0.130, "ASSUMED", "no measurement found"),
        bend_ratio=_ONE, f_cut=_CUT, E=200e6, E_note="ASSUMED, petiole value [24] as stand-in", k_root=2.5),
    "ripe_fruit": OrganParams(
        f_pull=R(7.0, 12.0, 17.0, "SOURCED", "[21] straight pull, most values 7 to 17 N, proportional to the diameter; [18] cites 13.9 N"),
        m_peel=NONE, bend_ratio=R(0.20, 0.25, 0.32, "SOURCED", "[21] 90 deg bent 1.5 to 5.5 N, typically 3 N against 12 N; 45 deg 4 to 10 N fits the linear rule"),
        f_cut=_CUT, E=200e6, E_note="ASSUMED, petiole value [24] as stand-in", k_root=INF, d_ref=1.75e-3, detach_at="end"),
    "unripe_fruit": OrganParams(
        f_pull=R(10.0, 15.0, 20.0, "ASSUMED", "attachment weakens with ripeness, so stronger than ripe"),
        m_peel=NONE, bend_ratio=R(0.25, 0.32, 0.40, "ASSUMED", "as ripe fruit, a little tougher"),
        f_cut=_CUT, E=200e6, E_note="ASSUMED", k_root=INF, d_ref=1.75e-3, detach_at="end"),
}
PARAMS["turning_fruit"] = PARAMS["ripe_fruit"]
# cucumber: docs/research_cucumber.md chapter 5 (source numbers of that file)
_CU = dict(bend_ratio=_ONE, E_note="ASSUMED")
_CUT_CU = R(8.0, 12.0, 18.0, "ASSUMED", "cucumber peduncle value (12 N) used for this organ")
CUCUMBER: dict[str, OrganParams] = {
    "old_leaf": OrganParams(R(8.0, 15.0, 25.0, "ASSUMED", "no source found"), R(.10, .18, .30, "ASSUMED"), f_cut=_CUT_CU, E=150e6, k_root=6.0, **_CU),
    "leaf": OrganParams(R(25.0, 40.0, 60.0, "ASSUMED"), R(.18, .28, .45, "ASSUMED"), f_cut=_CUT_CU, E=150e6, k_root=8.0, **_CU),
    "side_shoot": OrganParams(R(3.0, 5.0, 9.0, "ASSUMED", "small side shoot, no source found"), R(.03, .06, .10, "ASSUMED"), f_cut=R(3.0, 6.0, 10.0, "ASSUMED"), E=80e6, k_root=4.0, **_CU),
    "ripe_fruit": OrganParams(R(9.7, 15.0, 20.3, "SOURCED", "[22] pickling cucumber, means of 9.7 to 20.3 N, no effect of size; most break with the stalk attached"), R(.15, .25, .4, "ASSUMED"), f_cut=R(9.0, 12.0, 15.0, "SOURCED", "[18] 12 N; spread ASSUMED"), E=150e6, k_root=6.0, **_CU),
}
CUCUMBER["unripe_fruit"] = CUCUMBER["ripe_fruit"]
# artificial strawberries of the lab mock-up (out/lab). Nothing was measured yet: every number is ASSUMED and has a wide range on purpose, so that a policy meets everything the real parts may do.
# To be measured on the mock-up with a spring scale: force that pulls a fruit off its wire, straight and bent; force that pulls a spray out of the foam;
# weight of a fruit; a known weight at a known lever until the wire stays bent. RemovalEnvCfg -> LabEnvCfg.fruit_pull takes the result.
_WIRE = dict(f_cut=R(30.0, 60.0, 90.0, "ASSUMED", "wire core: not to be cut by the tool"), E=1.5e9, E_note="ASSUMED: iron wire of .8 mm in 2.5 mm (.5 mm in 1.7 mm) plastic, averaged over the section", m_yield=R(.015, .025, .050, "ASSUMED", "bare .8 mm iron core at 200 to 350 MPa: .017 to .030 N m; a plastic coat of 2.9 mm adds little to that for small bends and about as much again near 1 rad per joint"))
LAB: dict[str, OrganParams] = {
    "peduncle": OrganParams(R(20.0, 30.0, 45.0, "ASSUMED", "foot of the spray FIXED in the foam (glue, tape or a peg); only pushed into EPS it would hold a few N and come out before the fruit comes off"), R(.30, .50, .80, "ASSUMED", "as above"), bend_ratio=_ONE, k_root=6.0, **{**_WIRE, "m_yield": R(.030, .050, .080, "ASSUMED", "above the .022 to .042 N m that the sprays bear at the foot by their own weight (with fruits of 4 to 7 g, ASSUMED as well) while they keep the shape of the photo")}),
    "leaf": OrganParams(R(20.0, 30.0, 45.0, "ASSUMED", "as the sprays"), R(.30, .50, .80, "ASSUMED"), bend_ratio=_ONE, k_root=4.0, **_WIRE),
    "ripe_fruit": OrganParams(R(5.0, 10.0, 17.0, "ASSUMED", "plugged or glued on the wire, not measured; upper half as real fruit [21]"), NONE, bend_ratio=R(.20, .45, 1.0, "ASSUMED", "from real fruit [21] to a plug that does not care about bending"), k_root=INF, detach_at="end", **{**_WIRE, "m_yield": R(.004, .007, .014, "ASSUMED", "thin branch wire, .5 mm core")}),
}
LAB["unripe_fruit"] = LAB["turning_fruit"] = LAB["ripe_fruit"]
CROPS = {"strawberry": PARAMS, "cucumber": CUCUMBER, "lab": LAB}


@dataclass(frozen=True)
class Tissue:
    """Numbers shared by all organs."""

    density: float = 950.0                         # kg/m3, stalks (ASSUMED, water-rich tissue)
    k_blade: float = 0.004                         # N m/rad, leaflet hinge: petiolule plus midrib flex (ASSUMED)
    k_detach_lin: float = 2.0e4                    # N/m, attachment spring: 0.6 mm at 12 N (numerics)
    beta_lin: float = 0.002                        # s, damping of the attachment springs = beta * stiffness (numerics)
    min_link_mass: float = 1.0e-4                  # kg (numerics)
    min_inertia: float = 1.5e-7                    # kg m2, added to every link (numerics)
    dummy_mass: float = 2.0e-5                     # kg, the three carrier links of a detach group (numerics)
    dummy_inertia: float = 1.0e-7                  # kg m2 (numerics)
    twist: bool = False                            # True: stalk joints get a third, twisting DOF
    drag: float = 5.0                              # 1/s, air drag of leaf blades as linear and angular damping: a falling leaf reaches about 2 m/s (ASSUMED)
    friction: tuple = (0.9, 0.7)                   # static, dynamic, plant tissue against rubber (ASSUMED)
    grip_limit: float = 10.0                       # N, finger force that bruises fruit or crushes a peduncle (SOURCED [18])


TISSUE = Tissue()
TISSUES = {"lab": Tissue(density=1600.0, k_blade=0.010, friction=(0.7, 0.5))}      # plastic-coated wire, polyester leaves, glossy moulded fruits (all ASSUMED); other crops: TISSUE


def table(crop: str = "strawberry") -> str:
    """Readable list of all thresholds with their status."""
    out = []
    for c, p in CROPS[crop].items():
        for k in ("f_pull", "m_peel", "bend_ratio", "f_cut"):
            r = getattr(p, k)
            if r.nom != INF:
                out.append(f"{c:14s} {k:10s} {r.lo:7.3f} {r.nom:7.3f} {r.hi:7.3f}  {r.status:8s} {r.note}")
        out.append(f"{c:14s} E          {p.E/1e6:7.0f} MPa                {p.E_note}")
    return "\n".join(out)


if __name__ == "__main__":
    print("\n\n".join(f"{c}\n{table(c)}" for c in CROPS))
