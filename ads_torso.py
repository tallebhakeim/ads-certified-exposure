"""
Where the beam actually lands: certified exposure map on a human trunk.
=======================================================================

The one-dimensional result answers "how long", not "where". A real beam meets a
curved body, so the absorbed power density varies over the trunk and the warning
margin varies with it. This module maps that variation and keeps the guarantee.

Geometry and approximations, each with the number that justifies it
------------------------------------------------------------------
* The trunk is a circular cylinder of radius a = 0.15 m, axis vertical, lit by a
  horizontally propagating beam. The surface azimuth phi measured from the beam
  axis is also the local angle of incidence.
* Geometrical optics on the surface is valid because k a = 2 pi a / lambda is
  about 300 at 95 GHz, so the curvature is invisible to the wave.
* Refraction inside the tissue is nearly normal whatever the incidence, because
  the refractive index modulus is about 2.8: the internal angle never exceeds
  21 degrees and the path-length correction to the depth profile stays under
  7 per cent. The one-dimensional depth profile therefore applies at every phi.
* Lateral conduction is negligible: the beam and the projection factor vary over
  about 80 mm of arc, while the thermal diffusion length over 20 s is 2.8 mm, a
  ratio of 0.035. Each point of the trunk heats as an independent column.
* The absorbed power density at azimuth phi is

      APD(phi) = S0 * beam(x) * cos(phi) * T(phi)

  with T the Fresnel power transmittance into the lossy half space, computed for
  both polarisations, and x = a sin(phi) the lateral offset in the beam.

Because the bioheat problem is exactly linear in the source, one certified
trajectory serves every point: the temperature at azimuth phi is the reference
trajectory scaled by APD(phi)/APD(0), and the certified bracket scales with it.
The map is therefore certified everywhere at the cost of a single solve.

Run:  python3 ads_torso.py
"""
import json
import numpy as np
import ads_transient as A
from ads_phantom import ads_phantom, _EPS95, FREQ, result_path
from helmholtz1d import C0, TISSUE

A_TRUNK = 0.15          # trunk radius [m]
W_BEAM = 0.75           # beam 1/e^2 radius [m] (1.5 m spot)
S0 = 1.0e4              # on-axis incident power density [W/m^2]


def fresnel(theta, pol="both"):
    """Power transmittance into the lossy skin half space at incidence theta."""
    er, ei = _EPS95["skin95"]
    nc = np.sqrt(complex(er, -ei))
    ct = np.cos(theta)
    ctt = np.sqrt(1.0 - (np.sin(theta) / nc) ** 2)
    rs = (ct - nc * ctt) / (ct + nc * ctt)
    rp = (nc * ct - ctt) / (nc * ct + ctt)
    Ts, Tp = 1 - np.abs(rs) ** 2, 1 - np.abs(rp) ** 2
    return {"s": Ts, "p": Tp, "both": 0.5 * (Ts + Tp)}[pol]


def apd_map(phi, pol="both", s0=S0, beam=True):
    """Absorbed power density [W/m^2] at trunk azimuth phi [rad]."""
    x = A_TRUNK * np.sin(phi)
    prof = np.exp(-2.0 * (x / W_BEAM) ** 2) if beam else 1.0
    return s0 * prof * np.cos(phi) * np.vectorize(fresnel)(phi, pol)


def s_equivalent(apd):
    """Incident power density that would deposit `apd` at normal incidence.

    The reference trajectory is stored per unit INCIDENT power density, so an
    oblique column is scaled by its absorbed density divided by the
    normal-incidence transmittance, not by the absorbed density itself.
    """
    return apd / fresnel(0.0)


def reference_trajectory(ph, t_end=70.0, dt=0.05, frac=80, rf=3):
    """One certified run at S0; returns the scaled trajectory function."""
    r = A.run_case(ph, S0, t_end=t_end, dt=dt, h_skin_frac=frac, rf=rf)
    return dict(t=r["t"], g_surf=r["dT_surf"] / S0, g_bas=r["dT_bas"] / S0,
                b_surf=r["B_surf"] / S0, b_bas=r["B_bas"] / S0,
                T0s=float(r["Tb_surf"]), T0b=float(r["Tb_bas"]))


def endpoints_at(ref, apd):
    """Certified endpoints for a column receiving `apd`, by exact linearity."""
    t = ref["t"]
    Ts = ref["T0s"] + apd * ref["g_surf"]; Bs = apd * ref["b_surf"]
    Tb = ref["T0b"] + apd * ref["g_bas"];  Bb = apd * ref["b_bas"]
    tp_lo = A._first_crossing(t, Ts + Bs, A.T_PAIN)
    tp_hi = A._first_crossing(t, Ts - Bs, A.T_PAIN)
    tb_lo = A._first_crossing(t, A.omega(t, Tb + Bb), 1.0)
    tb_hi = A._first_crossing(t, A.omega(t, Tb - Bb), 1.0)
    return tp_lo, tp_hi, tb_lo, tb_hi


def half_width(phi, flag):
    """Arc half-width [m] of the region where `flag` is true, from the axis."""
    if not flag.any():
        return 0.0
    return A_TRUNK * float(np.max(np.abs(phi[flag])))


def main():
    ph = ads_phantom()
    lam = C0 / FREQ
    print("=== certified exposure map on a trunk, 95 GHz ===")
    print(f"trunk radius {A_TRUNK*1e2:.0f} cm, k a = {2*np.pi*A_TRUNK/lam:.0f}, "
          f"beam 1/e^2 radius {W_BEAM*1e2:.0f} cm, on-axis "
          f"{S0/1e4:.1f} W/cm2")
    nc = np.sqrt(complex(*[_EPS95["skin95"][0], -_EPS95["skin95"][1]]))
    print(f"|n| = {abs(nc):.2f}  ->  internal angle <= "
          f"{np.degrees(np.arcsin(1/abs(nc))):.1f} deg, path-length correction "
          f"<= {(1/np.cos(np.arcsin(1/abs(nc)))-1)*100:.1f}%")
    alpha_th = 0.37 / 3.75951e6
    print(f"lateral conduction: diffusion length over 20 s = "
          f"{np.sqrt(4*alpha_th*20)*1e3:.1f} mm against an 80 mm variation scale")

    print(f"\nnormal-incidence transmittance : s {fresnel(0.,'s'):.3f}  "
          f"p {fresnel(0.,'p'):.3f}  (1D model {ph.exact_Pabs()/(1/(2*np.sqrt(4e-7*np.pi/8.8541878128e-12))):.3f})")

    ref = reference_trajectory(ph)
    phi = np.radians(np.linspace(-88, 88, 353))
    rows = []
    for pol in ("s", "p", "both"):
        apd = apd_map(phi, pol)
        seq = s_equivalent(apd)
        tp = np.array([endpoints_at(ref, a)[0] for a in seq])
        tb = np.array([endpoints_at(ref, a)[2] for a in seq])
        win = tb - tp
        pain = np.isfinite(tp); burn = np.isfinite(tb)
        rows.append(dict(pol=pol, apd_peak=float(apd.max()),
                         t_pain_axis=float(tp[len(tp)//2]),
                         t_burn_axis=float(tb[len(tb)//2]),
                         window_axis=float(win[len(win)//2]),
                         pain_hw=float(half_width(phi, pain)),
                         burn_hw=float(half_width(phi, burn))))
        print(f"\npolarisation {pol}: peak APD {apd.max():.0f} W/m2 on axis")
        print(f"{'azimuth':>8} {'arc [cm]':>9} {'APD [W/m2]':>11} {'t_pain':>8} "
              f"{'t_burn':>8} {'window':>8}")
        for d in (0, 20, 40, 60, 75, 85):
            i = int(np.argmin(np.abs(phi - np.radians(d))))
            f = lambda v: "  none" if not np.isfinite(v) else f"{v:6.2f}"
            print(f"{d:>7} deg {A_TRUNK*np.radians(d)*1e2:>9.1f} {apd[i]:>11.0f} "
                  f"{f(tp[i]):>8} {f(tb[i]):>8} {f(win[i]):>8}")
        print(f"  pain patch half-width {half_width(phi, pain)*1e2:.1f} cm, "
              f"burn patch half-width {half_width(phi, burn)*1e2:.1f} cm "
              f"(within {ref['t'][-1]:.0f} s)")

    # egress: the escape speed below which the window closes
    print("\n=== egress against the window, on axis ===")
    print(f"escape distance taken as the beam radius, {W_BEAM*1e2:.0f} cm, so the")
    print("person reaches the 1/e^2 contour where the power density is 13.5 per cent")
    print("of peak. v* is the walking speed below which the burn arrives first.")
    print(f"{'S [W/cm2]':>10} {'t_pain':>8} {'t_burn':>8} {'window':>8} "
          f"{'v* (react 0.2 s)':>17} {'v* (react 0.5 s)':>17}")
    egress = []
    for S in (0.5, 1.0, 2.0, 3.0):
        apd = apd_map(np.array([0.0]), "both", s0=S * 1e4)[0]
        tp_lo, _, tb_lo, _ = endpoints_at(ref, s_equivalent(apd))
        w = tb_lo - tp_lo
        vs = []
        for react in (0.2, 0.5):
            avail = w - react
            vs.append(W_BEAM / avail if (np.isfinite(avail) and avail > 0) else 0.0)
        egress.append(dict(S=S, t_pain=round(float(tp_lo), 2),
                           t_burn=None if not np.isfinite(tb_lo) else round(float(tb_lo), 2),
                           window=None if not np.isfinite(w) else round(float(w), 2),
                           v_crit_02=round(float(vs[0]), 3),
                           v_crit_05=round(float(vs[1]), 3)))
        f = lambda v: "  none" if not np.isfinite(v) else f"{v:6.2f}"
        print(f"{S:>10.1f} {tp_lo:>8.2f} {f(tb_lo):>8} {f(w):>8} "
              f"{vs[0]:>16.3f}m/s {vs[1]:>16.3f}m/s")
    print("\nFor comparison, unimpeded walking is 1.2-1.4 m/s, and pedestrian flow")
    print("in a dense crowd falls below 0.3 m/s and approaches zero at crush density.")

    # per-azimuth table for the manuscript (unpolarised)
    apd_u = apd_map(phi, "both")
    seq_u = s_equivalent(apd_u)
    tp_u = np.array([endpoints_at(ref, a)[0] for a in seq_u])
    tb_u = np.array([endpoints_at(ref, a)[2] for a in seq_u])
    arc_rows = []
    for d in (0, 20, 40, 60, 75, 85):
        i = int(np.argmin(np.abs(phi - np.radians(d))))
        fin = lambda v: None if not np.isfinite(v) else round(float(v), 3)
        arc_rows.append(dict(deg=d, arc_cm=float(A_TRUNK * np.radians(d) * 1e2),
                             apd=float(apd_u[i]), t_pain=fin(tp_u[i]),
                             t_burn=fin(tb_u[i]), window=fin(tb_u[i] - tp_u[i])))
    out = dict(trunk=dict(a=A_TRUNK, w_beam=W_BEAM, ka=2*np.pi*A_TRUNK/lam,
                          n_abs=abs(nc), rows=rows, arc=arc_rows), egress=egress)
    with open(result_path("results_torso.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nresults_torso.json written")
    return ref, phi


if __name__ == "__main__":
    main()
