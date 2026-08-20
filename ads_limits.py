"""
The exposure set against the ICNIRP (2020) and IEEE (2019) restrictions.
=======================================================================

Above 6 GHz both documents restrict the same quantity, the power density
absorbed at the body surface, spatially averaged over 4 cm2 and over 6 min, and
both set the same numbers: 100 W m-2 for occupational or restricted exposure and
20 W m-2 for the general public or unrestricted exposure.

What makes the comparison worth doing here is that ICNIRP states the DOSIMETRIC
ANCHOR behind those numbers: an absorbed power density of approximately
200 W m-2 is what produces the operational adverse health effect threshold of a
5 degree C local temperature rise in Type-1 tissue between 6 and 300 GHz. That
is a thermal statement, so the present model can be tested against it directly,
independently of the human pain data used elsewhere in this work.

Three comparisons are produced.

1. Level. The incident and absorbed power densities against the reference levels
   of ICNIRP Table 6 and the basic restrictions of ICNIRP Table 2, which the
   IEEE dosimetric reference limits match.
2. Anchor. The steady-state surface rise the present model gives at the
   200 W m-2 that ICNIRP associates with 5 degrees C.
3. Time. The instant at which a continuous exposure reaches the brief-interval
   reference level of ICNIRP Table 7, set against the instant at which it
   reaches 5 degrees C, the pain threshold, and the burn criterion.

Run:  python3 ads_limits.py
"""
import json
import numpy as np
import ads_transient as A
from ads_phantom import ads_phantom, incident_Sinc, FREQ, result_path

F_GHZ = FREQ / 1e9
W_CM2 = 1e4

# ICNIRP (2020) Table 6, local exposure, 6 min average, >6 to <300 GHz [W m-2]
REF_OCC = 275.0 / F_GHZ ** 0.177
REF_PUB = 55.0 / F_GHZ ** 0.177
# ICNIRP (2020) Table 2, basic restriction on absorbed power density [W m-2]
BR_OCC, BR_PUB = 100.0, 20.0
# ICNIRP dosimetric anchor: the absorbed power density said to produce the
# operational adverse health effect threshold of 5 degrees C in Type-1 tissue
ANCHOR_APD, ANCHOR_DT = 200.0, 5.0
# ICNIRP (2020) Table 7, brief intervals: Uinc [kJ m-2] = ref * 0.36 * shape(t)
shape = lambda t: 0.05 + 0.95 * np.sqrt(t / 360.0)


def brief_limit_time(s_inc, ref):
    """Instant at which a steady exposure s_inc reaches the Table 7 limit."""
    f = lambda t: s_inc * t - ref * 360.0 * shape(t)
    lo, hi = 1e-6, 360.0
    if f(hi) < 0:
        return np.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def main():
    ph = ads_phantom()
    tr = ph.exact_Pabs() / incident_Sinc()
    print("=== the exposure against the restrictions at "
          f"{F_GHZ:.0f} GHz ===")
    print(f"ICNIRP Table 6 reference level, occupational : {REF_OCC:8.1f} W m-2")
    print(f"ICNIRP Table 6 reference level, public       : {REF_PUB:8.1f} W m-2")
    print(f"ICNIRP Table 2 basic restriction, occ / pub  : "
          f"{BR_OCC:8.1f} / {BR_PUB:.1f} W m-2 (4 cm2, 6 min)")
    print("IEEE C95.1-2019 dosimetric reference limits match those two values.")

    # ---- 1. level ---------------------------------------------------------
    print("\n1. LEVEL")
    print(f"{'S [W/cm2]':>10} {'S_inc':>9} {'APD':>9} {'x ref occ':>10} "
          f"{'x ref pub':>10} {'x BR occ':>9} {'x BR pub':>9}")
    levels = []
    for S in (0.5, 1.0, 2.0, 3.0):
        sinc = S * W_CM2
        apd = sinc * tr
        levels.append(dict(S=S, S_inc=sinc, APD=round(apd, 0),
                           x_ref_occ=round(sinc / REF_OCC, 1),
                           x_ref_pub=round(sinc / REF_PUB, 1),
                           x_br_occ=round(apd / BR_OCC, 1),
                           x_br_pub=round(apd / BR_PUB, 1)))
        print(f"{S:>10.1f} {sinc:>9.0f} {apd:>9.0f} {sinc/REF_OCC:>10.0f} "
              f"{sinc/REF_PUB:>10.0f} {apd/BR_OCC:>9.0f} {apd/BR_PUB:>9.0f}")

    # ---- 2. the dosimetric anchor -----------------------------------------
    print("\n2. THE 5 DEGREE C ANCHOR")
    print(f"ICNIRP associates an absorbed {ANCHOR_APD:.0f} W m-2 with a "
          f"{ANCHOR_DT:.0f} deg C local rise (Sasaki et al. 2017).")
    s_anchor = ANCHOR_APD / tr
    r = A.run_case(ph, s_anchor, t_end=1800.0, dt=2.0, h_skin_frac=80, rf=3,
                   certify=False)
    dT_ss = float(r["dT_surf"][-1])
    r6 = A.run_case(ph, s_anchor, t_end=360.0, dt=1.0, h_skin_frac=80, rf=3,
                    certify=False)
    dT_6 = float(r6["dT_surf"][-1])
    print(f"present model at that absorbed density: steady surface rise "
          f"{dT_ss:.2f} deg C, and {dT_6:.2f} deg C at 6 min")
    print(f"deviation from the {ANCHOR_DT:.0f} deg C anchor: "
          f"{(dT_ss-ANCHOR_DT)/ANCHOR_DT*100:+.1f} per cent at steady state")
    print("\nspread over the plausible surface and perfusion conditions")
    print(f"{'h_conv':>7} {'perfusion':>10} {'dT_ss':>8} {'vs anchor':>10}")
    spread = []
    for hc, sc, lbl in [(12., 1.5, "wind, high perfusion"), (8., 1.0, "nominal"),
                        (4., 1.0, "still air"), (8., .3, "low perfusion"),
                        (4., .3, "still air, low perfusion"),
                        (2., .2, "insulated, low perfusion")]:
        rr = A.run_case(ph, s_anchor, t_end=1800.0, dt=2.0, h_skin_frac=80, rf=3,
                        certify=False, hc=hc,
                        wb_scale={"skin95": sc, "fat95": sc, "muscle95": sc})
        d = float(rr["dT_surf"][-1])
        spread.append(dict(h_conv=hc, perfusion=sc, case=lbl, dT=round(d, 2),
                           dev_pct=round((d - ANCHOR_DT) / ANCHOR_DT * 100, 1)))
        print(f"{hc:>7.0f} {sc:>10.2f} {d:>8.2f} {(d-ANCHOR_DT)/ANCHOR_DT*100:>9.1f}%"
              f"   {lbl}")
    lo = min(x["dT"] for x in spread); hi = max(x["dT"] for x in spread)
    print(f"\nThe model gives {lo:.1f} to {hi:.1f} deg C where ICNIRP takes "
          f"{ANCHOR_DT:.0f}, so the anchor of the restrictions is the more")
    print("conservative of the two at steady state, which is the direction a "
          "protection")
    print("standard should err in. The discrepancy is confined to the steady "
          "state: the")
    print("seconds-scale rise is governed by heat capacity and conduction, not "
          "by perfusion")
    print("or surface convection, which is why the 3 s comparison with human "
          "data agrees")
    print("to 7 per cent while this one differs by a quarter.")

    # ---- 3. the ladder of times -------------------------------------------
    print("\n3. TIME, for continuous exposure")
    print(f"{'S [W/cm2]':>10} {'pub Table 7':>12} {'occ Table 7':>12} "
          f"{'+5 deg C':>10} {'t_pain':>9} {'t_burn':>9}")
    ladder = []
    for S in (0.5, 1.0, 2.0, 3.0):
        sinc = S * W_CM2
        rr = A.run_case(ph, sinc, t_end=70.0, dt=0.05, h_skin_frac=80, rf=3)
        e = A.endpoints(rr)
        t5 = A._first_crossing(rr["t"], rr["dT_surf"], ANCHOR_DT)
        tpub = brief_limit_time(sinc, REF_PUB)
        tocc = brief_limit_time(sinc, REF_OCC)
        f = lambda v: "  none" if not np.isfinite(v) else f"{v:6.2f}"
        ladder.append(dict(S=S, t_pub=round(tpub, 4), t_occ=round(tocc, 4),
                           t_5C=round(float(t5), 3),
                           t_pain=round(e["t_pain"][0], 3),
                           t_burn=None if not np.isfinite(e["t_burn"][0])
                           else round(e["t_burn"][0], 3)))
        print(f"{S:>10.1f} {tpub:>11.3f}s {tocc:>11.3f}s {t5:>9.2f}s "
              f"{f(e['t_pain'][0]):>9} {f(e['t_burn'][0]):>9}")
    l1 = [x for x in ladder if x["S"] == 1.0][0]
    print(f"\nAt 1 W cm-2 the public brief-interval reference level is passed at "
          f"{l1['t_pub']:.3f} s and the")
    print(f"occupational one at {l1['t_occ']:.3f} s, that is "
          f"{l1['t_pain']/l1['t_occ']:.0f} and {l1['t_pain']/l1['t_pub']:.0f} times "
          f"before the exposure is felt.")
    out = dict(freq_GHz=F_GHZ, ref_occ=round(REF_OCC, 1), ref_pub=round(REF_PUB, 1),
               br_occ=BR_OCC, br_pub=BR_PUB, transmittance=round(tr, 3),
               anchor=dict(apd=ANCHOR_APD, dT_icnirp=ANCHOR_DT,
                           dT_model_steady=round(dT_ss, 2),
                           dT_model_6min=round(dT_6, 2),
                           deviation_pct=round((dT_ss - ANCHOR_DT) / ANCHOR_DT * 100, 1),
                           spread=spread, dT_lo=lo, dT_hi=hi),
               levels=levels, ladder=ladder)
    with open(result_path("results_limits.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nresults_limits.json written")


if __name__ == "__main__":
    main()
