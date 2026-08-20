"""
Driver: certified 95 GHz skin exposure endpoints.
=================================================

Sections
  0. validation   : blind comparison with published human-volunteer data
  1. verification : the certified bracket is O(h^2) and CONTAINS the reference;
                    separate (uncertified) study of the time-step error
  2. main result  : certified t_pain, t_burn, escape window and safety ratio R
                    as a function of incident power density
  3. sensitivity  : which physiological and environmental parameters move R
  4. bursts       : thermal accumulation under repeated short exposures

Everything printed is also written to `results.json`, which the manuscript
generator reads, so that no number is ever retyped by hand.

Run:  python3 ads_run.py
"""
import json
import numpy as np
import ads_transient as A
from ads_phantom import ads_phantom, penetration_depth, incident_Sinc, FREQ, ETA0, result_path
from helmholtz1d import TISSUE, C0

W_CM2 = 1e4
SEP = "=" * 78
R = {}                                    # collected results -> results.json

# Walters et al. (2000), Health Phys 78:259. 94 GHz, 3 s pulses, mean pulse
# fluence at the prickling-pain threshold, peak and baseline skin temperature.
WALTERS = dict(fluence_kJ_m2=37.5, t_pulse=3.0, T_peak=43.9, T_base=34.0)
WALTERS["S_inc"] = WALTERS["fluence_kJ_m2"] * 1e3 / WALTERS["t_pulse"]
WALTERS["dT"] = WALTERS["T_peak"] - WALTERS["T_base"]

GRID = dict(dt=0.05, frac=80, rf=3, t_end=70.0)


def sec(t):
    print("\n" + SEP + f"\n{t}\n" + SEP)


def _fmt(pair, w=6, p=2):
    lo, hi = pair
    return f"{'> t_end':>{2*w+3}}" if not np.isfinite(hi) else f"[{lo:{w}.{p}f}, {hi:{w}.{p}f}]"


def _pair(e, k):
    return [None if not np.isfinite(v) else round(float(v), 4) for v in e[k]]


# ---------------------------------------------------------------------------
def validation(ph):
    sec("0. VALIDATION against published human-volunteer data")
    w = WALTERS
    print(f"Walters et al. (2000), Health Phys 78:259, doi 10.1097/00004032-200003000-00003")
    print(f"94 GHz, {w['t_pulse']:.0f} s pulses. Mean pulse fluence at the prickling-pain")
    print(f"threshold {w['fluence_kJ_m2']} kJ/m2, i.e. {w['S_inc']:.0f} W/m2, producing a peak skin")
    print(f"temperature of {w['T_peak']} deg C from a {w['T_base']} deg C baseline: dT = {w['dT']:.1f} K.")
    print("\nThe model is run at that fluence with NO parameter fitting.")
    print(f"{'h_conv':>7} {'T_air':>6} {'T_base [C]':>11} {'dT(3 s) [K]':>13} "
          f"{'bracket [K]':>13} {'vs measured':>12}")
    rows = []
    for hc, Ta in [(8., 25.), (10., 22.), (6., 28.)]:
        r = A.run_case(ph, w["S_inc"], t_end=w["t_pulse"], dt=0.0125,
                       h_skin_frac=GRID["frac"], rf=GRID["rf"], hc=hc, T_air=Ta)
        v, B = r["dT_surf"][-1], r["B_surf"][-1]
        dev = (v - w["dT"]) / w["dT"] * 100
        rows.append(dict(h_conv=hc, T_air=Ta, T_base=round(float(r["Tb_surf"]), 2),
                         dT=round(float(v), 3), bracket=round(float(B), 4),
                         deviation_pct=round(float(dev), 1)))
        print(f"{hc:>7.0f} {Ta:>6.0f} {r['Tb_surf']:>11.2f} {v:>13.3f} "
              f"{'+/-'+format(B,'.4f'):>13} {dev:>11.1f}%")
    dev = max(abs(x["deviation_pct"]) for x in rows)
    print(f"\nAgreement within {dev:.1f} per cent of the measured rise. The residual does")
    print("not depend on the surface boundary condition, so it cannot be absorbed by")
    print("tuning the convection coefficient.")

    sinc = 1.0 * W_CM2
    apd = sinc * ph.exact_Pabs() / incident_Sinc()
    print("\nExposure level in relation to the ICNIRP (2020) local limits above 6 GHz")
    print(f"  incident power density S_inc             : {sinc:>9.0f} W/m2")
    print(f"  absorbed power density APD               : {apd:>9.0f} W/m2")
    print(f"  ratio to the 20 W/m2 general-public limit: {apd/20:>9.0f} x")
    print(f"  ratio to the 100 W/m2 occupational limit : {apd/100:>9.0f} x")
    bursts = {}
    for b in (3.0, 10.0):
        bursts[str(int(b))] = round(float(apd * b / 360), 1)
        print(f"  a {b:.0f} s burst averaged over 6 min        : {apd*b/360:>9.1f} W/m2"
              f"  ({apd*b/360/20:.1f} x public)")
    print("  (the ICNIRP local limits are 4 cm2, 6 min averages, so the instantaneous")
    print("   ratios are context, not a compliance statement)")
    # ---- second, independent check: the injury endpoint against swine data --
    print("\n--- injury onset against Parker et al. (2024), 95 GHz swine, 5 s ---")
    print("Observed: superficial injury from about 2 W/cm2, partial thickness from")
    print("about 6 W/cm2, full thickness above 15 W/cm2, with a 1.7 cm FWHM spot.")
    print(f"{'S [W/cm2]':>10} {'T_surf(5 s)':>12} {'Omega at basal':>15} "
          f"{'depth of Omega=1':>17}")
    prows = []
    for S in (1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 15.0):
        rr = A.run_case(ph, S * W_CM2, t_end=5.0, dt=0.02, h_skin_frac=GRID["frac"],
                        rf=2, certify=False)
        y = (rr["xc"] - rr["xc"][0]) * 1e6
        T = rr["Tb"][None, :] + rr["U"]
        rate = A.HM_P * np.exp(-A.HM_DE / (A.R_GAS * (T + 273.15)))
        om = np.trapezoid(rate, dx=float(np.diff(rr["t"])[0]), axis=0)
        hit = y[om >= 1.0]
        depth = float(hit.max()) if len(hit) else 0.0
        Ts = float(rr["Tb_surf"] + rr["dT_surf"][-1])
        ob = float(np.interp(A.Y_BASAL * 1e6, y, om))
        prows.append(dict(S=S, T_surf=round(Ts, 1), omega_basal=float(f"{ob:.3e}"),
                          depth_um=round(depth, 0)))
        print(f"{S:>10.1f} {Ts:>12.1f} {ob:>15.2e} {depth:>16.0f}um")
    onset = next(r["S"] for r in prows if r["depth_um"] > 0)
    print(f"\nThe model places the onset of irreversible injury between "
          f"{prows[prows.index(next(r for r in prows if r['S']==onset))-1]['S']:.1f} and "
          f"{onset:.1f} W/cm2, against the 2 W/cm2 at which superficial injury is")
    print("first reported. Above 3 W/cm2 the surface exceeds 70 deg C, past the")
    print("validity of a constant-property model, so the severity gradient there is")
    print("qualitative. Note also that Omega = 1 at the basal layer is the threshold of")
    print("irreversible EPIDERMAL injury, which presents clinically as a superficial")
    print("burn; partial-thickness injury requires the damage to reach into the dermis.")

    R["validation"] = dict(walters=w, rows=rows, max_deviation_pct=dev,
                           parker=prows, parker_onset=onset,
                           APD_at_1Wcm2=round(float(apd), 0),
                           burst_6min_avg=bursts)


# ---------------------------------------------------------------------------
def verification(ph):
    sec("1. VERIFICATION")
    d, _ = penetration_depth()
    tr = ph.exact_Pabs() / incident_Sinc()
    print(f"95 GHz field penetration depth in skin : {d*1e6:.1f} um")
    print(f"transmittance APD / S_inc              : {tr:.3f}")

    ref = A.run_case(ph, W_CM2, t_end=5.0, dt=GRID["dt"], h_skin_frac=640, rf=1,
                     certify=False)
    dT_ref = float(ref["dT_surf"][-1])
    print(f"\nreference surface rise at t = 5 s (h = lam/640): {dT_ref:.6f} K")
    print("\ncertified spatial bracket on the surface rise at t = 5 s")
    print(f"{'h':>10} {'nelem':>7} {'lo [K]':>12} {'hi [K]':>12} "
          f"{'contains':>9} {'width%':>9} {'rate':>6}")
    rows, prev = [], None
    for frac in [10, 20, 40, 80, 160]:
        r = A.run_case(ph, W_CM2, t_end=5.0, dt=GRID["dt"], h_skin_frac=frac,
                       rf=GRID["rf"])
        v, B = float(r["dT_surf"][-1]), float(r["B_surf"][-1])
        rate = None if prev is None else round(float(np.log2(prev / B)), 2)
        prev = B
        ok = bool(v - B <= dT_ref <= v + B)
        rows.append(dict(h=f"lam/{frac}", nelem=int(len(r["xc"]) - 1),
                         lo=round(v - B, 6), hi=round(v + B, 6), contains=ok,
                         width_pct=round(2 * B / v * 100, 4), rate=rate))
        print(f"{'lam/'+str(frac):>10} {len(r['xc'])-1:>7} {v-B:>12.6f} {v+B:>12.6f} "
              f"{str(ok):>9} {2*B/v*100:>8.4f}% {'' if rate is None else rate:>6}")

    print("\ntime-step error (NOT certified: controlled by refinement)")
    print(f"{'dt [s]':>8} {'dT(5 s) [K]':>14} {'change':>10}")
    dtrows, prev = [], None
    for dt in [0.2, 0.1, 0.05, 0.025, 0.0125]:
        r = A.run_case(ph, W_CM2, t_end=5.0, dt=dt, h_skin_frac=80, rf=1,
                       certify=False)
        v = float(r["dT_surf"][-1])
        ch = None if prev is None else round(abs(v - prev), 6)
        prev = v
        dtrows.append(dict(dt=dt, dT=round(v, 6), change=ch))
        print(f"{dt:>8.4f} {v:>14.6f} {'' if ch is None else format(ch,'.2e'):>10}")

    print("\nendpoint robustness to the time step (S = 1 W/cm2)")
    print(f"{'dt [s]':>8} {'t_pain':>9} {'t_burn':>9} {'window':>9} {'R':>7}")
    eprows = []
    for dt in [0.2, 0.1, 0.05, 0.025]:
        r = A.run_case(ph, W_CM2, t_end=30., dt=dt, h_skin_frac=80, rf=GRID["rf"],
                       certify=False)
        e = A.endpoints(r)
        eprows.append(dict(dt=dt, t_pain=round(e["t_pain"][0], 3),
                           t_burn=round(e["t_burn"][0], 3),
                           window=round(e["window"][0], 3), R=round(e["R"][0], 3)))
        print(f"{dt:>8.4f} {e['t_pain'][0]:>9.3f} {e['t_burn'][0]:>9.3f} "
              f"{e['window'][0]:>9.3f} {e['R'][0]:>7.3f}")
    spread = max(abs(x["R"] - eprows[-1]["R"]) / eprows[-1]["R"] for x in eprows) * 100
    print(f"R varies by {spread:.2f} per cent over an eightfold change in the time step.")
    R["verification"] = dict(penetration_um=round(d * 1e6, 1), transmittance=round(tr, 3),
                             dT_ref=round(dT_ref, 6), mesh=rows, dt=dtrows,
                             endpoints_vs_dt=eprows, R_spread_pct=round(spread, 2))


# ---------------------------------------------------------------------------
def main_result(ph):
    sec("2. MAIN RESULT: certified pain, burn and escape window vs power density")
    print("continuous exposure, subject unable to leave the beam")
    print(f"\n{'S [W/cm2]':>10} {'t_pain [s]':>17} {'t_burn [s]':>17} "
          f"{'window [s]':>17} {'R = t_b/t_p':>15}")
    out, rows = [], []
    for S in [0.25, 0.5, 1.0, 2.0, 3.0]:
        r = A.run_case(ph, S * W_CM2, t_end=GRID["t_end"], dt=GRID["dt"],
                       h_skin_frac=GRID["frac"], rf=GRID["rf"])
        e = A.endpoints(r)
        out.append((S, r, e))
        rows.append(dict(S=S, t_pain=_pair(e, "t_pain"), t_burn=_pair(e, "t_burn"),
                         window=_pair(e, "window"), R=_pair(e, "R")))
        print(f"{S:>10.2f} {_fmt(e['t_pain']):>17} {_fmt(e['t_burn']):>17} "
              f"{_fmt(e['window']):>17} {_fmt(e['R'],5,3):>15}")
    fin = [x for x in rows if x["R"][0]]
    Rs = [x["R"][0] for x in fin]
    print(f"\nR spans [{min(Rs):.2f}, {max(Rs):.2f}] over a sixfold change in power density.")
    R["main"] = dict(rows=rows, R_min=round(min(Rs), 3), R_max=round(max(Rs), 3))
    return out


# ---------------------------------------------------------------------------
def sensitivity(ph):
    sec("3. SENSITIVITY at S = 1 W/cm2")
    cases = [
        ("nominal (25 C air, h = 8 W/m2/K)", {}),
        ("perfusion x 0.1 (vasoconstricted)",
         dict(wb_scale={"skin95": .1, "fat95": .1, "muscle95": .1})),
        ("perfusion 0 (avascular limit)",
         dict(wb_scale={"skin95": 0., "fat95": 0., "muscle95": 0.})),
        ("hot still air (35 C, h = 4)", dict(T_air=35., hc=4.)),
        ("cold wind (5 C, h = 25)", dict(T_air=5., hc=25.)),
    ]
    print(f"{'case':>36} {'T_base':>7} {'t_pain [s]':>16} {'t_burn [s]':>16} "
          f"{'window [s]':>16} {'R':>14}")
    rows = []
    for lbl, kw in cases:
        r = A.run_case(ph, W_CM2, t_end=GRID["t_end"], dt=GRID["dt"],
                       h_skin_frac=GRID["frac"], rf=GRID["rf"], **kw)
        e = A.endpoints(r)
        rows.append(dict(case=lbl, T_base=round(float(r["Tb_surf"]), 2),
                         t_pain=_pair(e, "t_pain"), t_burn=_pair(e, "t_burn"),
                         window=_pair(e, "window"), R=_pair(e, "R")))
        print(f"{lbl:>36} {r['Tb_surf']:>7.2f} {_fmt(e['t_pain']):>16} "
              f"{_fmt(e['t_burn']):>16} {_fmt(e['window']):>16} {_fmt(e['R'],4,2):>14}")

    print("\nepidermal thickness (basal-layer depth), nominal ambient")
    print(f"{'y_basal [um]':>13} {'t_burn [s]':>17} {'window [s]':>17} {'R':>14}")
    thick = []
    for yb in [30e-6, 50e-6, 80e-6, 150e-6, 400e-6]:
        r = A.run_case(ph, W_CM2, t_end=GRID["t_end"], dt=GRID["dt"],
                       h_skin_frac=GRID["frac"], rf=GRID["rf"], y_basal=yb)
        e = A.endpoints(r)
        thick.append(dict(y_basal_um=yb * 1e6, t_burn=_pair(e, "t_burn"),
                          window=_pair(e, "window"), R=_pair(e, "R")))
        print(f"{yb*1e6:>13.0f} {_fmt(e['t_burn']):>17} {_fmt(e['window']):>17} "
              f"{_fmt(e['R'],4,2):>14}")

    print("\npain threshold (the least well constrained input)")
    r = A.run_case(ph, W_CM2, t_end=GRID["t_end"], dt=GRID["dt"],
                   h_skin_frac=GRID["frac"], rf=GRID["rf"])
    print(f"{'T_pain [C]':>11} {'t_pain [s]':>16} {'window [s]':>16} {'R':>14}")
    pain = []
    for Tp in [42., 43., 44., 45.]:
        e = A.endpoints(r, T_pain=Tp)
        pain.append(dict(T_pain=Tp, t_pain=_pair(e, "t_pain"),
                         window=_pair(e, "window"), R=_pair(e, "R")))
        print(f"{Tp:>11.0f} {_fmt(e['t_pain']):>16} {_fmt(e['window']):>16} "
              f"{_fmt(e['R'],4,2):>14}")
    R["sensitivity"] = dict(cases=rows, thickness=thick, pain_threshold=pain)


# ---------------------------------------------------------------------------
def bursts(ph):
    sec("4. REPEATED 3 s BURSTS at 1 W/cm2 (thermal accumulation)")
    print(f"{'gap [s]':>8} {'peak T_surf [C]':>16} {'t_burn [s]':>17} {'bursts':>8}")
    out, rows = [], []
    for off in [3., 5., 10., 20.]:
        r = A.run_case(ph, W_CM2, t_end=120., dt=GRID["dt"],
                       h_skin_frac=GRID["frac"], rf=GRID["rf"], duty=(3., off))
        e = A.endpoints(r)
        tb = e["t_burn"][0]
        nb = int(np.ceil(tb / (3. + off))) if np.isfinite(tb) else None
        peak = float((r["Tb_surf"] + r["dT_surf"]).max())
        out.append((off, r, e))
        rows.append(dict(gap=off, peak_T=round(peak, 1), t_burn=_pair(e, "t_burn"),
                         n_bursts=nb))
        print(f"{off:>8.1f} {peak:>16.1f} {_fmt(e['t_burn']):>17} "
              f"{'-' if nb is None else nb:>8}")
    R["bursts"] = rows
    return out


# ---------------------------------------------------------------------------
def scaling(ph):
    """The closed form behind the two headline numbers.

    The Pennes problem is LINEAR in the source, so the whole trajectory scales
    exactly with the incident power density: dT(t) = S g(t) with g independent
    of S. Over the relevant window g is a power law, g(t) = C t^alpha, with
    alpha between 1/2 (semi-infinite conduction) and 1 (adiabatic). The
    Arrhenius rate doubles roughly every kelvin, so the burn criterion behaves
    as a nearly fixed temperature T_burn*, just as pain is a fixed temperature.
    Both thresholds are therefore fixed temperature RISES above the baseline,
    and

        R = t_burn / t_pain = (dT_burn / dT_pain)^(1/alpha)

    which contains no S at all, while each individual time scales as
    S^(-1/alpha). The escape window inherits that exponent.
    """
    sec("5. THE SCALING LAW BEHIND THE TWO NUMBERS")
    r1 = A.run_case(ph, W_CM2, t_end=30., dt=GRID["dt"], h_skin_frac=GRID["frac"],
                    rf=GRID["rf"], certify=False)
    r3 = A.run_case(ph, 3 * W_CM2, t_end=30., dt=GRID["dt"], h_skin_frac=GRID["frac"],
                    rf=GRID["rf"], certify=False)
    lin = float(np.max(np.abs(r3["dT_surf"] - 3 * r1["dT_surf"])
                       / np.maximum(3 * r1["dT_surf"], 1e-12)))
    print(f"linearity, dT(3S) = 3 dT(S): max relative deviation {lin:.2e}")

    t, g = r1["t"], r1["dT_surf"] / W_CM2
    m = (t >= 0.5) & (t <= 20.)
    a, lnC = np.polyfit(np.log(t[m]), np.log(g[m]), 1)
    alpha = float(a)
    resid = float(np.max(np.abs(np.exp(lnC) * t[m] ** alpha - g[m]) / g[m]) * 100)
    print(f"power-law fit of g on 0.5-20 s: alpha = {alpha:.4f}, "
          f"max residual {resid:.1f} per cent")
    steep = A.HM_DE / (A.R_GAS * (59 + 273.15) ** 2)
    print(f"Arrhenius steepness at 59 deg C: {steep:.3f} per K, i.e. the rate "
          f"doubles every {np.log(2)/steep:.2f} K")

    print("\nburn is effectively a fixed temperature; the law carries no free parameter")
    print(f"{'case':>26} {'T_base':>7} {'T_burn* [C]':>12} {'ratio':>7} "
          f"{'R law':>7} {'R computed':>11} {'dev':>7}")
    cases = [(f"S = {S} W/cm2", S * W_CM2, {}) for S in (0.5, 1.0, 2.0, 3.0)] + [
        ("hot still air", W_CM2, dict(T_air=35., hc=4.)),
        ("cold wind", W_CM2, dict(T_air=5., hc=25.)),
        ("perfusion 0", W_CM2, dict(wb_scale={"skin95": 0., "fat95": 0., "muscle95": 0.})),
    ]
    rows, Tstars, devs = [], [], []
    for lbl, S, kw in cases:
        r = A.run_case(ph, S, t_end=GRID["t_end"], dt=GRID["dt"],
                       h_skin_frac=GRID["frac"], rf=GRID["rf"], **kw)
        e = A.endpoints(r)
        tb, tp = e["t_burn"][0], e["t_pain"][0]
        Tstar = float(np.interp(tb, r["t"], e["Tb"]))
        T0 = float(r["Tb_surf"])
        ratio = (Tstar - T0) / (A.T_PAIN - T0)
        Rlaw = ratio ** (1 / alpha)
        dev = abs(Rlaw - tb / tp) / (tb / tp) * 100
        Tstars.append(Tstar); devs.append(dev)
        rows.append(dict(case=lbl, T_base=round(T0, 2), T_burn_star=round(Tstar, 2),
                         ratio=round(ratio, 3), R_law=round(Rlaw, 3),
                         R_computed=round(tb / tp, 3), dev_pct=round(dev, 1)))
        print(f"{lbl:>26} {T0:>7.2f} {Tstar:>12.2f} {ratio:>7.3f} {Rlaw:>7.3f} "
              f"{tb/tp:>11.3f} {dev:>6.1f}%")
    print(f"\nT_burn* stays within [{min(Tstars):.1f}, {max(Tstars):.1f}] deg C across "
          f"every case; the law reproduces R to {max(devs):.1f} per cent at worst, "
          f"{np.mean(devs):.1f} per cent on average.")

    rows_m = [x for x in R["main"]["rows"] if x["window"][0]]
    S = np.array([x["S"] for x in rows_m]); w = np.array([x["window"][0] for x in rows_m])
    p = np.polyfit(np.log(S), np.log(w), 1)
    print(f"\nescape window vs power density: fitted exponent {p[0]:.2f} "
          f"(theory -1/alpha = {-1/alpha:.2f}); doubling S divides the window "
          f"by {2**(-p[0]):.1f}, NOT by two.")
    R["scaling"] = dict(linearity=lin, alpha=round(alpha, 4), fit_residual_pct=round(resid, 1),
                        arrhenius_doubling_K=round(float(np.log(2) / steep), 2),
                        T_burn_star=[round(min(Tstars), 1), round(max(Tstars), 1)],
                        rows=rows, max_dev_pct=round(max(devs), 1),
                        mean_dev_pct=round(float(np.mean(devs)), 1),
                        window_exponent=round(float(p[0]), 3),
                        window_halving_factor=round(float(2 ** (-p[0])), 2))


if __name__ == "__main__":
    ph = ads_phantom()
    validation(ph)
    verification(ph)
    main_result(ph)
    sensitivity(ph)
    bursts(ph)
    scaling(ph)
    R["grid"] = GRID
    R["tissue"] = {k: dict(eps_r=TISSUE[k][0], sigma=round(TISSUE[k][1], 2),
                           rho=TISSUE[k][2], k=A.THERMAL[k][0],
                           rho_c=A.THERMAL[k][1], W_b=A.THERMAL[k][2])
                   for k in ("skin95", "fat95", "muscle95")}
    R["model"] = dict(freq_GHz=FREQ / 1e9, y_basal_um=A.Y_BASAL * 1e6,
                      T_pain=A.T_PAIN, T_art=A.T_ART, HM_P=A.HM_P, HM_dE=A.HM_DE)
    with open(result_path("results.json"), "w") as f:
        json.dump(R, f, indent=1)
    print("\nresults.json written")
