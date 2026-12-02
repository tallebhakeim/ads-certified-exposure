"""
The power density above which the escape window no longer protects.
====================================================================

Added for the revision of HPJ-D-26-00154 (Reviewer 1). The escape window
w(S) = t_burn(S) - t_pain(S) falls with the incident power density S. We ask for
the value S* at which it falls to the time a person needs to act on the pain:

  * aversion  : w = 0.25 s, the time to turn the exposed skin away (no egress);
  * egress    : w = t_react + d / v, with d = 0.75 m (the beam radius, as in
                ads_torso.py), t_react = 0.2 or 0.5 s and v = 1.2 or 1.4 m/s
                (unimpeded walking).

Because the bioheat problem is exactly linear in the source, one certified
trajectory per unit S gives the certified endpoints at every S. Above 3 W/cm2 the
times are fractions of a second, so the reference is recomputed with a fine time
step and its time-step error is checked by halving the step. S* is located by
bisection on the two sides of the certified window, which gives a bracket on S*.

Run:  python3 ads_threshold.py
"""
import json
import numpy as np
import ads_transient as A
from ads_phantom import ads_phantom, result_path

S0 = 1.0e4                 # reference incident power density [W/m^2]
D_ESC = 0.75               # escape distance = beam radius [m]


def reference(ph, t_end, dt):
    r = A.run_case(ph, S0, t_end=t_end, dt=dt, h_skin_frac=80, rf=3)
    return dict(t=r["t"], g_s=r["dT_surf"] / S0, g_b=r["dT_bas"] / S0,
                b_s=r["B_surf"] / S0, b_b=r["B_bas"] / S0,
                T0s=float(r["Tb_surf"]), T0b=float(r["Tb_bas"]))


def window_at(ref, S):
    """Certified (lower, upper) escape window and the surface T at the burn."""
    t, s = ref["t"], S * 1e4
    Ts = ref["T0s"] + s * ref["g_s"]; Bs = s * ref["b_s"]
    Tb = ref["T0b"] + s * ref["g_b"]; Bb = s * ref["b_b"]
    tp_lo = A._first_crossing(t, Ts + Bs, A.T_PAIN)
    tp_hi = A._first_crossing(t, Ts - Bs, A.T_PAIN)
    tb_lo = A._first_crossing(t, A.omega(t, Tb + Bb), 1.0)
    tb_hi = A._first_crossing(t, A.omega(t, Tb - Bb), 1.0)
    Tsurf_burn = float(np.interp(tb_lo, t, Ts)) if np.isfinite(tb_lo) else np.nan
    Tbas_burn = float(np.interp(tb_lo, t, Tb)) if np.isfinite(tb_lo) else np.nan
    return dict(t_pain=(tp_lo, tp_hi), t_burn=(tb_lo, tb_hi),
                window=(tb_lo - tp_hi, tb_hi - tp_lo), T_surf_burn=Tsurf_burn,
                T_bas_burn=Tbas_burn)


def s_star(get_ref, target, lo=0.6, hi=60.0, side=0, tol=1e-4):
    """S at which side `side` (0 lower, 1 upper) of the window equals target.
    get_ref(S) returns the reference trajectory appropriate at S."""
    f = lambda S: window_at(get_ref(S), S)["window"][side] - target
    if not (f(lo) > 0 > f(hi)):
        return np.nan
    while hi - lo > tol * lo:
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    return 0.5 * (lo + hi)


def main():
    ph = ads_phantom()
    print("=== power density at which the escape window closes ===")
    # short horizon and fine step above 3 W/cm2, long horizon below; each at two
    # time steps so the temporal error of every threshold is measured
    fine = {dt: reference(ph, t_end=4.0, dt=dt) for dt in (4e-4, 2e-4)}
    long_ = {dt: reference(ph, t_end=60.0, dt=dt) for dt in (1e-2, 5e-3)}
    ref = fine[2e-4]
    pick = lambda S, k: (fine if S >= 3.0 else long_)[k]
    fine_dt, long_dt = (2e-4, 4e-4), (5e-3, 1e-2)

    # consistency with Table 4 at 3 W/cm2 (computed there with a coarser step)
    w3 = window_at(ref, 3.0)
    print(f"check at 3 W/cm2: window [{w3['window'][0]:.4f}, {w3['window'][1]:.4f}] s")

    targets = [("aversion 0.25 s", 0.25, None, None)]
    for react in (0.2, 0.5):
        for v in (1.4, 1.2):
            targets.append((f"egress react {react} s, v {v} m/s",
                            react + D_ESC / v, react, v))
    # impeded movement: dense-crowd flow (Helbing et al. 2007)
    for v in (0.3, 0.1):
        targets.append((f"crowd react 0.5 s, v {v} m/s", 0.5 + D_ESC / v, 0.5, v))
    rows = []
    print(f"{'criterion':>30} {'w* [s]':>7} {'S* [W/cm2]':>20} {'dt/2 shift':>10} "
          f"{'t_pain':>7} {'t_burn':>7} {'T_surf':>7}")
    for name, w_t, react, v in targets:
        # the window is longest on its upper side, so the upper side closes last:
        # S* from the upper side is the larger (less conservative) end
        gf = lambda S: pick(S, fine_dt[0] if S >= 3.0 else long_dt[0])
        gc = lambda S: pick(S, fine_dt[1] if S >= 3.0 else long_dt[1])
        s_lo = s_star(gf, w_t, side=0)
        s_hi = s_star(gf, w_t, side=1)
        s_coarse = s_star(gc, w_t, side=0)
        e = window_at(gf(s_lo), s_lo)
        shift = abs(s_coarse - s_lo) / s_lo * 100
        rows.append(dict(criterion=name, w_target=round(w_t, 4), react=react, v=v,
                         S_star=[round(s_lo, 3), round(s_hi, 3)],
                         dt_shift_pct=round(shift, 2),
                         t_pain=round(e["t_pain"][0], 4),
                         t_burn=round(e["t_burn"][0], 4),
                         T_surf_burn=round(e["T_surf_burn"], 1),
                         T_bas_burn=round(e["T_bas_burn"], 1)))
        print(f"{name:>30} {w_t:>7.3f} [{s_lo:7.3f}, {s_hi:7.3f}] {shift:>9.2f}% "
              f"{e['t_pain'][0]:>7.3f} {e['t_burn'][0]:>7.3f} {e['T_surf_burn']:>7.1f}")

    # independent check: the closed-form scaling w ~ S^p from Table 4 (0.5-3 W/cm2)
    with open(result_path("results.json")) as f:
        D = json.load(f)
    p = D["scaling"]["window_exponent"]
    row3 = next(r for r in D["main"]["rows"] if r["S"] == 3.0)
    w3_tab = row3["window"][0]
    for r in rows:
        r["S_star_powerlaw"] = round(3.0 * (r["w_target"] / w3_tab) ** (1.0 / p), 2)
    print("\npower-law extrapolation from Table 4 (exponent "
          f"{p:.2f}):", [r["S_star_powerlaw"] for r in rows])

    # sweep for the figure, 0.5 to 30 W/cm2, each S on the reference suited to it
    sweep = []
    for S in [float(x) for x in np.round(np.geomspace(0.5, 30, 25), 4)]:
        e = window_at(pick(S, fine_dt[0] if S >= 3.0 else long_dt[0]), S)
        sweep.append(dict(S=S, t_pain=round(e["t_pain"][0], 4),
                          t_burn=round(e["t_burn"][0], 4),
                          window=[round(e["window"][0], 4), round(e["window"][1], 4)],
                          T_surf_burn=round(e["T_surf_burn"], 1)))
        print(f"S {S:7.3f}  t_pain {e['t_pain'][0]:.4f}  t_burn {e['t_burn'][0]:.4f}  "
              f"window {e['window'][0]:.4f}  T_surf at burn {e['T_surf_burn']:.1f} C")

    out = dict(d_escape=D_ESC, dt_fine=list(fine_dt), dt_long=list(long_dt), thresholds=rows, sweep=sweep)
    with open(result_path("results_threshold.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nresults_threshold.json written")


if __name__ == "__main__":
    main()
