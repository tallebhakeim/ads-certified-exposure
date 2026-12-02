"""
Publication figures for the 95 GHz certified-exposure manuscript.

Deterministic: every panel is computed from `ads_transient`, and every annotated
number is read back from `results.json` (written by ads_run.py), so no value is
retyped by hand.

Run:  python3 ads_run.py && python3 make_figures.py
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import ads_transient as A
from ads_phantom import ads_phantom, penetration_depth, result_path

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "figure.dpi": 200,
                     "savefig.bbox": "tight"})
W_CM2 = 1e4
_CACHE = {}


def res(name="results.json"):
    """Load a results file on demand, so importing this module needs no output."""
    if name not in _CACHE:
        _CACHE[name] = json.load(open(result_path(name)))
    return _CACHE[name]


def fig_path(name):
    return os.path.join("figures" if os.path.isdir("figures") else ".", name)


ph = ads_phantom()


def run(S, **kw):
    kw.setdefault("t_end", res()["grid"]["t_end"])
    return A.run_case(ph, S, dt=res()["grid"]["dt"], h_skin_frac=res()["grid"]["frac"], rf=res()["grid"]["rf"], **kw)


# --- Fig 1: the certified chain -------------------------------------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    boxes = [(0.1, "plane wave\n95 GHz\n$S_{inc}$"),
             (2.1, "Helmholtz\nlayered skin\n$\\rightarrow$ APD"),
             (4.1, "transient Pennes\n$M/\\Delta t + K$\ncoercive"),
             (6.1, "Arrhenius\n$\\Omega(t)$ at the\nbasal layer"),
             (8.1, "$t_{pain}$, $t_{burn}$\n$R$, window\nENCLOSED")]
    for x, t in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.15), 1.7, 1.1, boxstyle="round,pad=0.06",
                                    fc="#eef3fa" if x < 8 else "#fdeeee",
                                    ec="#33527a" if x < 8 else "#a33"))
        ax.text(x + 0.85, 1.7, t, ha="center", va="center", fontsize=8)
        if x < 8:
            ax.add_patch(FancyArrowPatch((x + 1.75, 1.7), (x + 2.05, 1.7),
                                         arrowstyle="-|>", mutation_scale=11,
                                         color="0.35"))
    ax.text(5.0, 0.55, "exact Galerkin projection $P^{T}AP$  $\\Rightarrow$  "
            "residual $\\perp$ coarse space  $\\Rightarrow$  one time-invariant adjoint "
            "sequence  $\\Rightarrow$  bracket at every step",
            ha="center", va="center", fontsize=7.5, color="#33527a")
    ax.text(5.0, 2.65, "monotonicity of the Arrhenius integrand carries the temperature "
            "enclosure into the endpoints", ha="center", va="center", fontsize=7.5,
            color="#a33")
    fig.savefig(fig_path("fig1_chain.png")); plt.close(fig)


# --- Fig 2: blind validation against Walters et al. (2000) ------------------
def fig2():
    w = res()["validation"]["walters"]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for hc, Ta, ls in [(8., 25., "-"), (10., 22., "--"), (6., 28., ":")]:
        r = run(w["S_inc"], t_end=w["t_pulse"], hc=hc, T_air=Ta)
        ax.plot(r["t"], r["Tb_surf"] + r["dT_surf"], ls, lw=1.2, color="C0",
                label=f"model, $h$={hc:.0f} W m$^{{-2}}$K$^{{-1}}$, $T_a$={Ta:.0f} $^\\circ$C")
    ax.plot([w["t_pulse"]], [w["T_peak"]], "o", ms=7, mfc="none", mew=1.6,
            color="C3", label="Walters et al. (2000), measured")
    ax.errorbar([w["t_pulse"]], [w["T_peak"]], yerr=[0.6], color="C3", capsize=3, lw=1.2)
    ax.set_xlabel("time [s]"); ax.set_ylabel("skin surface temperature [$^\\circ$C]")
    ax.set_title(f"94-95 GHz, {w['S_inc']:.0f} W m$^{{-2}}$, no fitted parameter")
    ax.legend(loc="upper left", framealpha=.9); ax.grid(alpha=.3)
    fig.savefig(fig_path("fig2_validation.png")); plt.close(fig)


# --- Fig 3: the certified bracket ------------------------------------------
def fig3():
    m = res()["verification"]["mesh"]; ref = res()["verification"]["dT_ref"]
    n = np.array([x["nelem"] for x in m], float)
    lo = np.array([x["lo"] for x in m]); hi = np.array([x["hi"] for x in m])
    wd = np.array([x["width_pct"] for x in m])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax[0].fill_between(n, lo, hi, color="C0", alpha=.3, label="certified bracket")
    ax[0].plot(n, lo, "C0-", lw=1); ax[0].plot(n, hi, "C0-", lw=1)
    ax[0].axhline(ref, color="C3", ls="--", lw=1.2, label="reference ($h=\\lambda/640$)")
    ax[0].set_xscale("log"); ax[0].set_xlabel("elements")
    ax[0].set_ylabel("surface rise at $t$ = 5 s [K]")
    ax[0].set_title("the bracket contains the reference at every $h$")
    ax[0].legend(); ax[0].grid(alpha=.3, which="both")
    ax[1].loglog(n, wd, "o-", color="C0", label="relative width")
    ax[1].loglog(n, wd[0] * (n[0] / n) ** 2, "--", color="0.6", label="$O(h^2)$")
    ax[1].set_xlabel("elements"); ax[1].set_ylabel("bracket width [%]")
    ax[1].set_title("second-order convergence")
    ax[1].legend(); ax[1].grid(alpha=.3, which="both")
    fig.savefig(fig_path("fig3_bracket.png")); plt.close(fig)


# --- Fig 4: certified trajectory and the two endpoints ---------------------
def fig4():
    r = run(W_CM2); e = A.endpoints(r); t = r["t"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax[0].fill_between(t, e["Ts_lo"], e["Ts_hi"], color="C0", alpha=.4)
    ax[0].plot(t, e["Ts"], "C0-", lw=1.3, label="surface")
    ax[0].plot(t, e["Tb"], "C1-", lw=1.3,
               label=f"basal layer, {A.Y_BASAL*1e6:.0f} $\\mu$m")
    ax[0].axhline(A.T_PAIN, color="0.35", ls="--", lw=.9)
    ax[0].annotate("pain threshold", (1, A.T_PAIN + 1.2), fontsize=7.5, color="0.3")
    ax[0].axvline(e["t_pain"][0], color="0.5", ls=":", lw=1)
    ax[0].axvline(e["t_burn"][0], color="C3", ls=":", lw=1.2)
    ax[0].annotate(f"$t_p$ = {e['t_pain'][0]:.2f} s", (e["t_pain"][0] + .4, 70),
                   fontsize=7.5, color="0.3")
    ax[0].annotate(f"$t_b$ = {e['t_burn'][0]:.2f} s", (e["t_burn"][0] + .4, 70),
                   fontsize=7.5, color="C3")
    ax[0].axhspan(60, 78, color="0.75", alpha=.35, zorder=0)
    ax[0].annotate("beyond the constant-property model", (0.7, 74), fontsize=6.8,
                   color="0.35")
    ax[0].set_xlim(0, 25); ax[0].set_ylim(30, 78)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("temperature [$^\\circ$C]")
    ax[0].set_title("1 W cm$^{-2}$, continuous, unable to leave")
    ax[0].legend(loc="lower right")

    om = A.omega(t, e["Tb"])
    ax[1].semilogy(t, np.maximum(om, 1e-6), "C1-", lw=1.3)
    ax[1].fill_between(t, np.maximum(A.omega(t, e["Tb_lo"]), 1e-6),
                       np.maximum(A.omega(t, e["Tb_hi"]), 1e-6), color="C1", alpha=.4)
    ax[1].axhline(1.0, color="C3", ls="--", lw=1)
    ax[1].axhline(0.53, color="0.5", ls=":", lw=1)
    ax[1].annotate("$\\Omega$ = 1, epidermal injury", (1, 1.4), fontsize=7.5, color="C3")
    ax[1].annotate("$\\Omega$ = 0.53, onset", (1, 0.18), fontsize=7.5, color="0.4")
    ax[1].set_xlim(0, 25); ax[1].set_ylim(1e-6, 1e3)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("damage integral $\\Omega$", labelpad=1)
    ax[1].set_title("Arrhenius damage at the basal layer")
    ax[1].grid(alpha=.3, which="major")
    fig.savefig(fig_path("fig4_trajectory.png")); plt.close(fig)


# --- Fig 5: the two headline dependences -----------------------------------
def fig5():
    rows = [x for x in res()["main"]["rows"] if x["window"][0]]
    S = np.array([x["S"] for x in rows])
    wlo = np.array([x["window"][0] for x in rows])
    whi = np.array([x["window"][1] for x in rows])
    Rlo = np.array([x["R"][0] for x in rows]); Rhi = np.array([x["R"][1] for x in rows])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax[0].loglog(S, wlo, "o-", color="C0", label="escape window $t_b-t_p$")
    ax[0].fill_between(S, wlo, whi, color="C0", alpha=.4)
    ex = res()["scaling"]["window_exponent"]
    ax[0].loglog(S, wlo[0] * (S / S[0]) ** ex, "--", color="0.6",
                 label=f"$\\propto S^{{{ex:.2f}}}$")
    ax[0].axhspan(1, 3, color="C3", alpha=.12)
    ax[0].annotate("reaction and egress\nin a dense crowd", (0.55, 1.15), fontsize=7,
                   color="C3")
    ax[0].set_xlabel("incident power density [W cm$^{-2}$]")
    ax[0].set_ylabel("window [s]")
    ax[0].set_title("the absolute margin collapses as $1/S$")
    ax[0].legend(); ax[0].grid(alpha=.3, which="both")

    ax[1].semilogx(S, Rlo, "s-", color="C3")
    ax[1].fill_between(S, Rlo, Rhi, color="C3", alpha=.4)
    ax[1].axhline(1.0, color="k", lw=.8)
    ax[1].set_ylim(0, 8)
    ax[1].set_xlabel("incident power density [W cm$^{-2}$]")
    ax[1].set_ylabel("$R = t_{burn}/t_{pain}$")
    ax[1].set_title(f"the relative margin does not move ({res()['main']['R_min']:.1f}"
                    f" to {res()['main']['R_max']:.1f})")
    ax[1].grid(alpha=.3, which="both")
    fig.savefig(fig_path("fig5_window_ratio.png")); plt.close(fig)


# --- Fig 6: sensitivity ----------------------------------------------------
def fig6():
    s = res()["sensitivity"]
    labels, Rlo, Rhi, win = [], [], [], []
    for c in s["cases"]:
        labels.append(c["case"].split(" (")[0]); Rlo.append(c["R"][0])
        Rhi.append(c["R"][1]); win.append(c["window"][0])
    for c in s["thickness"]:
        labels.append(f"basal layer {c['y_basal_um']:.0f} $\\mu$m")
        Rlo.append(c["R"][0]); Rhi.append(c["R"][1]); win.append(c["window"][0])
    for c in s["pain_threshold"]:
        labels.append(f"$T_{{pain}}$ = {c['T_pain']:.0f} $^\\circ$C")
        Rlo.append(c["R"][0]); Rhi.append(c["R"][1]); win.append(c["window"][0])
    y = np.arange(len(labels))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 4.0), sharey=True)
    ax[0].barh(y, Rlo, color="C3", alpha=.75, height=.66)
    ax[0].axvline(res()["main"]["rows"][2]["R"][0], color="0.3", ls="--", lw=1)
    ax[0].set_yticks(y); ax[0].set_yticklabels(labels, fontsize=7.5)
    ax[0].invert_yaxis(); ax[0].set_xlabel("$R = t_{burn}/t_{pain}$")
    ax[0].set_title("relative margin"); ax[0].grid(alpha=.3, axis="x")
    ax[1].barh(y, win, color="C0", alpha=.75, height=.66)
    ax[1].axvline(res()["main"]["rows"][2]["window"][0], color="0.3", ls="--", lw=1)
    ax[1].set_xlabel("escape window [s]"); ax[1].set_title("absolute margin")
    ax[1].grid(alpha=.3, axis="x")
    fig.suptitle("sensitivity at 1 W cm$^{-2}$ (dashed: nominal case)", fontsize=9)
    fig.savefig(fig_path("fig6_sensitivity.png")); plt.close(fig)


# --- Fig 7: repeated bursts ------------------------------------------------
def fig7():
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for row in res()["bursts"]:
        off = row["gap"]
        r = run(W_CM2, t_end=120., duty=(3., off))
        ax.plot(r["t"], r["Tb_surf"] + r["dT_surf"], lw=1.1,
                label=f"3 s on / {off:.0f} s off"
                      + ("" if row["n_bursts"] is None
                         else f", $\\Omega$=1 after {row['n_bursts']}"))
    ax.axhline(A.T_PAIN, color="0.35", ls="--", lw=.9)
    ax.set_xlim(0, 120); ax.set_xlabel("time [s]")
    ax.set_ylabel("skin surface temperature [$^\\circ$C]")
    ax.set_title("thermal accumulation, 1 W cm$^{-2}$")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.savefig(fig_path("fig7_bursts.png")); plt.close(fig)


# --- Fig 8: the scaling law ------------------------------------------------
def fig8():
    sc = res()["scaling"]
    rows = sc["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    T = [r["T_burn_star"] for r in rows]
    lbl = [r["case"] for r in rows]
    ax[0].barh(np.arange(len(T)), T, color="C1", alpha=.75, height=.6)
    ax[0].set_xlim(50, 65)
    ax[0].set_yticks(np.arange(len(T))); ax[0].set_yticklabels(lbl, fontsize=7)
    ax[0].invert_yaxis()
    ax[0].axvspan(sc["T_burn_star"][0], sc["T_burn_star"][1], color="0.7", alpha=.35)
    ax[0].set_xlabel("basal temperature when $\\Omega$ = 1 [$^\\circ$C]")
    ax[0].set_title(f"burn behaves as a fixed temperature\n"
                    f"({sc['T_burn_star'][0]:.1f} to {sc['T_burn_star'][1]:.1f} "
                    f"$^\\circ$C, rate doubles every {sc['arrhenius_doubling_K']:.2f} K)")
    ax[0].grid(alpha=.3, axis="x")
    rl = np.array([r["R_law"] for r in rows]); rc = np.array([r["R_computed"] for r in rows])
    ax[1].plot([2, 7], [2, 7], "-", color="0.6", lw=1)
    ax[1].plot(rc, rl, "o", color="C3", ms=6)
    for x, y, t in zip(rc, rl, lbl):
        ax[1].annotate(t, (x, y), fontsize=6, xytext=(3, -6),
                       textcoords="offset points", color="0.35")
    ax[1].set_xlim(2, 7); ax[1].set_ylim(2, 7)
    ax[1].set_xlabel("$R$ computed"); ax[1].set_ylabel("$R$ from the law")
    ax[1].set_title(f"$R=(\\Delta T_b/\\Delta T_p)^{{1/\\alpha}}$, "
                    f"$\\alpha$={sc['alpha']:.3f}, one fit, no free parameter\n"
                    f"mean deviation {sc['mean_dev_pct']:.1f}%")
    ax[1].grid(alpha=.3)
    fig.savefig(fig_path("fig8_scaling.png")); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f(); print(f"  {f.__name__} done")


# --- Fig 9: where the beam lands on a trunk --------------------------------
def fig9():
    import ads_torso as TR
    RT = res("results_torso.json")
    ph = ads_phantom()
    ref = TR.reference_trajectory(ph)
    phi = np.radians(np.linspace(-89, 89, 359))
    apd = TR.apd_map(phi, "both")
    seq = TR.s_equivalent(apd)
    tp = np.array([TR.endpoints_at(ref, a)[0] for a in seq])
    tb = np.array([TR.endpoints_at(ref, a)[2] for a in seq])
    arc = TR.A_TRUNK * phi

    fig = plt.figure(figsize=(7.0, 5.4))
    # (a) trunk cross-section, absorbed power density
    ax = fig.add_subplot(2, 2, 1)
    th = np.linspace(-np.pi, np.pi, 721)
    ax.plot(TR.A_TRUNK * np.sin(th) * 1e2, TR.A_TRUNK * np.cos(th) * 1e2,
            "-", color="0.55", lw=1)
    sc = ax.scatter(TR.A_TRUNK * np.sin(phi) * 1e2, TR.A_TRUNK * np.cos(phi) * 1e2,
                    c=apd, cmap="inferno", s=9, vmin=0, vmax=apd.max())
    for y in np.linspace(-14, 14, 7):
        ax.annotate("", xy=(y, 22), xytext=(y, 32),
                    arrowprops=dict(arrowstyle="-|>", color="C0", lw=1))
    ax.plot([0], [TR.A_TRUNK * 1e2], "o", ms=5, mfc="none", mec="w", mew=1.4)
    ax.set_aspect("equal"); ax.set_xlim(-24, 24); ax.set_ylim(-20, 34)
    ax.set_xlabel("lateral [cm]"); ax.set_ylabel("towards the beam [cm]")
    ax.set_title("absorbed power density on the trunk", fontsize=8.5)
    cb = fig.colorbar(sc, ax=ax, fraction=.046, pad=.03)
    cb.set_label("APD [W m$^{-2}$]", fontsize=7.5); cb.ax.tick_params(labelsize=7)

    # (b) endpoints along the arc
    ax = fig.add_subplot(2, 2, 2)
    ax.plot(arc * 1e2, tp, "-", color="C0", lw=1.4, label="$t_{pain}$")
    ax.plot(arc * 1e2, tb, "-", color="C3", lw=1.4, label="$t_{burn}$")
    ax.fill_between(arc * 1e2, tp, np.where(np.isfinite(tb), tb, np.nan),
                    color="C1", alpha=.25, label="escape window")
    ax.set_yscale("log"); ax.set_ylim(1, 200)
    ax.set_xlabel("arc from the specular point [cm]"); ax.set_ylabel("time [s]")
    ax.set_title("the margin widens away from the specular point", fontsize=8.5)
    ax.legend(fontsize=7.5); ax.grid(alpha=.3, which="both")

    # (c) patch widths
    ax = fig.add_subplot(2, 2, 3)
    pol = [r["pol"] for r in RT["trunk"]["rows"]]
    pw = [r["pain_hw"] * 1e2 for r in RT["trunk"]["rows"]]
    bw = [r["burn_hw"] * 1e2 for r in RT["trunk"]["rows"]]
    y = np.arange(len(pol))
    ax.barh(y - .19, pw, height=.36, color="C0", alpha=.8, label="pain patch")
    ax.barh(y + .19, bw, height=.36, color="C3", alpha=.8, label="burn patch")
    ax.set_yticks(y); ax.set_yticklabels(["s pol.", "p pol.", "unpolarised"], fontsize=8)
    ax.set_xlabel("half-width along the arc [cm]")
    ax.set_title("injury concentrates where pain does not", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=.3, axis="x")
    ax.set_xlim(0, 26)

    # (d) critical escape speed
    ax = fig.add_subplot(2, 2, 4)
    S = [e["S"] for e in RT["egress"]]
    v2 = [e["v_crit_02"] for e in RT["egress"]]
    v5 = [e["v_crit_05"] for e in RT["egress"]]
    ax.plot(S, v2, "o-", color="C3", label="reaction 0.2 s")
    ax.plot(S, v5, "s--", color="C1", label="reaction 0.5 s")
    ax.axhspan(0, 0.3, color="0.6", alpha=.3)
    ax.annotate("dense-crowd flow", (0.55, 0.12), fontsize=7, color="0.25")
    ax.axhline(1.3, color="0.35", ls=":", lw=1)
    ax.annotate("unimpeded walking", (0.55, 1.35), fontsize=7, color="0.35")
    ax.set_xlabel("incident power density [W cm$^{-2}$]")
    ax.set_ylabel("critical escape speed $v^*$ [m s$^{-1}$]")
    ax.set_ylim(0, 1.6)
    ax.set_title("below $v^*$ the burn arrives first", fontsize=8.5)
    ax.legend(fontsize=7.5); ax.grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(fig_path("fig9_torso.png")); plt.close(fig)


# --- Fig 10: the exposure against the restrictions -------------------------
def fig10():
    RL = res("results_limits.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # (a) ladder of times
    lad = RL["ladder"]
    S = np.array([r["S"] for r in lad])
    series = [("t_pub", "ICNIRP public, Table 7", "C4", "v"),
              ("t_occ", "ICNIRP occupational, Table 7", "C2", "^"),
              ("t_5C", "+5 $^\\circ$C, the ICNIRP anchor", "C1", "s"),
              ("t_pain", "pain", "C0", "o"),
              ("t_burn", "epidermal injury, $\\Omega$ = 1", "C3", "D")]
    for key, lbl, c, m in series:
        y = np.array([np.nan if r[key] is None else r[key] for r in lad], float)
        ax[0].loglog(S, y, m + "-", color=c, ms=4.5, lw=1.1, label=lbl)
    ax[0].set_xlabel("incident power density [W cm$^{-2}$]")
    ax[0].set_ylabel("time from the start of exposure [s]")
    ax[0].set_title("the restrictions are passed before it is felt", fontsize=8.5)
    ax[0].legend(fontsize=6.4, loc="lower left"); ax[0].grid(alpha=.3, which="both")

    # (b) levels
    lv = [r for r in RL["levels"] if r["S"] == 1.0][0]
    names = ["ICNIRP / IEEE\npublic", "ICNIRP / IEEE\noccupational",
             "ICNIRP 5 $^\\circ$C\nanchor", "this exposure\nat 1 W cm$^{-2}$"]
    vals = [RL["br_pub"], RL["br_occ"], RL["anchor"]["apd"], lv["APD"]]
    cols = ["C4", "C2", "C1", "C3"]
    b = ax[1].bar(np.arange(4), vals, color=cols, alpha=.85, width=.62)
    ax[1].set_yscale("log"); ax[1].set_ylim(8, 3e4)
    ax[1].set_xticks(np.arange(4)); ax[1].set_xticklabels(names, fontsize=6.6)
    ax[1].set_ylabel("absorbed power density [W m$^{-2}$]")
    ax[1].set_title(f"{lv['x_br_pub']:.0f}x the public restriction, "
                    f"{lv['x_br_occ']:.0f}x the occupational", fontsize=8.5)
    for rect, v in zip(b, vals):
        ax[1].annotate(f"{v:.0f}", (rect.get_x() + rect.get_width() / 2, v * 1.15),
                       ha="center", fontsize=7)
    ax[1].grid(alpha=.3, axis="y", which="both")
    fig.tight_layout(); fig.savefig(fig_path("fig10_limits.png")); plt.close(fig)


# --- Fig 11: the power density at which the window closes (revision R1) -----
def fig11():
    """Escape window from 0.5 to 30 W/cm2 against the time an escape takes.

    Reads results_threshold.json (ads_threshold.py) and results.json.
    """
    RT = res("results_threshold.json")
    sw = RT["sweep"]
    S = np.array([r["S"] for r in sw])
    wlo = np.array([r["window"][0] for r in sw]); whi = np.array([r["window"][1] for r in sw])
    th = {r["criterion"]: r for r in RT["thresholds"]}
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.axvspan(0.25, 3.0, color="0.9", zorder=0)
    ax.annotate("range of\nTable 4", (0.62, 0.105), fontsize=7, color="0.35")
    ax.loglog(S, wlo, "-", color="C0", lw=1.5, label="escape window $t_{burn}-t_{pain}$")
    ax.fill_between(S, wlo, whi, color="C0", alpha=.4)
    free = [th[k]["w_target"] for k in th if k.startswith("egress")]
    ax.axhspan(min(free), max(free), color="C2", alpha=.25)
    ax.axhline(0.25, color="C3", lw=1.0, ls="--")
    crowd = [th[k] for k in th if k.startswith("crowd")]
    for c in crowd:
        ax.axhline(c["w_target"], color="C1", lw=0.9, ls=":")
    ax.annotate("aversion, 0.25 s", (0.55, 0.27), fontsize=7, color="C3")
    ax.annotate("free walking, reaction + egress", (0.55, 1.2), fontsize=7, color="C2")
    for c in crowd:
        ax.annotate(f"crowd flow {c['v']} m s$^{{-1}}$", (0.55, c["w_target"] * 1.08),
                    fontsize=7, color="C1")
    for k, col in [(k, "C3" if k.startswith("aversion") else
                    ("C1" if k.startswith("crowd") else "C2")) for k in th]:
        r = th[k]
        ax.plot([r["S_star"][0]], [r["w_target"]], "o", ms=4, color=col)
    ax.set_xlim(0.5, 30); ax.set_ylim(0.1, 50)
    ax.set_xlabel("incident power density [W cm$^{-2}$]")
    ax.set_ylabel("time [s]")
    ax.legend(loc="upper right"); ax.grid(alpha=.3, which="both")
    fig.savefig(fig_path("fig11_threshold.png")); plt.close(fig)
