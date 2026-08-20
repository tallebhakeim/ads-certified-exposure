"""
Certified transient skin temperature and thermal damage under 95 GHz exposure.
=============================================================================

Endpoint chain
--------------
    full-wave field  ->  APD  ->  transient Pennes bioheat  ->  Arrhenius damage

The quantity that carries the safety argument of a millimetre-wave crowd-control
system is not a temperature but a RATIO and a WINDOW:

    R  = t_burn / t_pain          (relative warning margin)
    dt = t_burn - t_pain          (absolute time available to get away)

The system is safe only if the pain reflex fires early enough, and long enough
before the epidermis is destroyed, for the subject to leave the beam. Published
values for these quantities are point estimates. Here they are ENCLOSED.

Certification
-------------
Backward Euler in time on the coercive Pennes operator, with A = M/dt + K
(K = conduction + perfusion + surface convection, M = rho c mass). The coarse
space is the exact Galerkin projection of the fine space (coarse operators are
formed as P^T A P with P the nested P1 prolongation), so the fine-space residual

    R^n = b + (M/dt) P u^{n-1} - A P u^n

is exactly orthogonal to the coarse space. The error E^n = u_fine^n - P u^n obeys

    A E^n = (M/dt) E^{n-1} + R^n ,    E^0 = 0 ,

and testing with the adjoint sequence zeta^(0) = A^-1 g,
zeta^(j) = A^-1 (M/dt) zeta^(j-1) (time invariant, so ONE sequence serves every
output time) telescopes to the exact identity

    g . E^m = sum_{j=0}^{m-1} w^(j) . R^{m-j} ,   w^(j) = zeta^(j) - I_h zeta^(j)

where the coarse interpolant I_h may be subtracted for free by orthogonality.
Cauchy-Schwarz in the A-norm then gives the guaranteed bound

    | g . E^m |  <=  sum_{j=0}^{m-1} ||w^(j)||_A ||R^{m-j}||_{A^-1} ,

an O(h^2) enclosure of the spatial discretisation error at EVERY time step,
obtained from two precomputed scalar sequences and one discrete convolution.

The enclosure is propagated to the endpoints by monotonicity: the Arrhenius
integrand increases with T, so bracketing T brackets the damage integral, and
therefore brackets both threshold-crossing times, their difference and their
ratio.

Honest limitation: the time-discretisation error is NOT certified here; it is
controlled by refinement and reported separately (dt study in ads_run.py).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
np.seterr(all="ignore")

from helmholtz1d import solve_fem, interface_mesh, C0, TISSUE
from ads_phantom import ads_phantom, FREQ, ETA0, penetration_depth

# ----------------------------------------------------------------------------
# physical constants and tissue data
# ----------------------------------------------------------------------------
T_ART = 37.0           # arterial blood temperature [deg C]
Y_BASAL = 80e-6        # depth of the basal layer (burn criterion) [m]
T_PAIN = 44.0          # skin-surface temperature at the pain threshold [deg C]

# Henriques-Moritz rate parameters for epidermal thermal damage.
# TODO(verify): Crossref-check P and dE against Henriques (1947) before the
# values enter the manuscript. Omega = 1 is the accepted second-degree (full
# epidermal necrosis) criterion, Omega = 0.53 the first-degree criterion.
HM_P = 3.1e98          # [1/s]
HM_DE = 6.27e5         # [J/mol]
R_GAS = 8.314462618

# (k [W/m/K], rho*c [J/m^3/K], W_b [W/m^3/K])
THERMAL = {
    "skin95":   (0.37, 1109.0 * 3390.0, 3000.0),
    "fat95":    (0.21,  911.0 * 2348.0,  800.0),
    "muscle95": (0.49, 1090.0 * 3421.0, 2700.0),
}

_GP = 0.5 + 0.5 * np.array([-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116])
_GW = 0.5 * np.array([0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451])


# ----------------------------------------------------------------------------
# mesh, prolongation and heat source
# ----------------------------------------------------------------------------
def tissue_mesh(ph, ht, forced=()):
    """Mesh of the tissue region, conforming to interfaces and forced depths."""
    te = ph.edges[1:-1]
    xs = [np.array([te[0]])]
    for a, b in zip(te[:-1], te[1:]):
        m = max(int(np.ceil((b - a) / ht)), 1)
        xs.append(a + np.arange(1, m + 1) * (b - a) / m)
    x = np.unique(np.concatenate(xs))
    if len(forced):
        x = np.unique(np.concatenate([x, te[0] + np.asarray(forced)]))
    return x


def refine(xc, rf):
    return np.unique(np.concatenate([np.linspace(xc[e], xc[e + 1], rf + 1)
                                     for e in range(len(xc) - 1)]))


def prolongation(xc, xf):
    """Sparse P1 interpolation matrix, fine nodes x coarse nodes (nested mesh)."""
    rows, cols, vals = [], [], []
    for i, y in enumerate(xf):
        e = min(np.searchsorted(xc, y, side="right") - 1, len(xc) - 2)
        e = max(e, 0)
        h = xc[e + 1] - xc[e]
        s = (y - xc[e]) / h
        rows += [i, i]; cols += [e, e + 1]; vals += [1.0 - s, s]
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(xf), len(xc)))


def make_Q(ph, S_inc):
    """Heat source Q(y) = sigma |E|^2 / 2 [W/m^3] from ONE fine full-wave solve,
    normalised to an incident power density S_inc [W/m^2]."""
    lam = C0 / (FREQ * np.sqrt(TISSUE["skin95"][0]))
    xw = interface_mesh(ph, lam / 400)
    _, E, _, _ = solve_fem(ph, x=xw)
    Emag2 = np.abs(E) ** 2
    scale = 2.0 * ETA0 * S_inc
    sig = np.array([ph.sigma_at(y) for y in xw])

    def Q(y):
        y = np.atleast_1d(y)
        return 0.5 * np.interp(y, xw, sig) * np.interp(y, xw, Emag2) * scale
    return Q


# ----------------------------------------------------------------------------
# assembly on one mesh
# ----------------------------------------------------------------------------
def assemble(ph, x, Q, h_conv, wb_scale):
    """Sparse (K, M, b): K = conduction + perfusion + surface convection."""
    n = len(x)
    Kd = np.zeros(n); Ko = np.zeros(n - 1)
    Md = np.zeros(n); Mo = np.zeros(n - 1)
    b = np.zeros(n); wsrc = np.zeros(n)
    ym = 0.5 * (x[:-1] + x[1:])
    for e in range(n - 1):
        he = x[e + 1] - x[e]
        name = ph.tissue_at(ym[e])
        k, rc, Wb = THERMAL[name]
        Wb = Wb * wb_scale.get(name, 1.0)
        Kd[e] += k / he + Wb * he / 3.0
        Kd[e + 1] += k / he + Wb * he / 3.0
        Ko[e] += -k / he + Wb * he / 6.0
        Md[e] += rc * he / 3.0; Md[e + 1] += rc * he / 3.0
        Mo[e] += rc * he / 6.0
        wsrc[e] += Wb * he / 2.0; wsrc[e + 1] += Wb * he / 2.0
        if Q is not None:
            xg = x[e] + _GP * he
            Qg = Q(xg)
            b[e] += he * np.sum(_GW * Qg * (1 - _GP))
            b[e + 1] += he * np.sum(_GW * Qg * _GP)
    Kd[0] += h_conv
    K = sp.diags([Ko, Kd, Ko], [-1, 0, 1], format="csc")
    M = sp.diags([Mo, Md, Mo], [-1, 0, 1], format="csc")
    return K, M, b, wsrc


def baseline(ph, x, h_conv, T_air, wb_scale):
    """Steady unexposed profile: -(kT')' + Wb(T - T_art) = 0, convective surface,
    T clamped to T_art at the deep end."""
    K, _, _, wsrc = assemble(ph, x, None, h_conv, wb_scale)
    n = len(x)
    rhs = wsrc * T_ART
    rhs[0] += h_conv * T_air
    Kf = K.tocsr()[: n - 1, : n - 1].tocsc()
    rhs = rhs[: n - 1] - np.asarray(K.tocsr()[: n - 1, n - 1].todense()).ravel() * T_ART
    T = np.empty(n); T[-1] = T_ART
    T[:-1] = spl.spsolve(Kf, rhs)
    return T


# ----------------------------------------------------------------------------
# certified transient solve
# ----------------------------------------------------------------------------
def run_case(ph, S_inc, t_end, dt, hc=8.0, T_air=25.0, wb_scale=None,
             h_skin_frac=40, rf=4, duty=None, certify=True, y_basal=None):
    """Backward-Euler transient temperature rise with a certified bracket on the
    surface and basal-layer trajectories.

    duty = (on, off) seconds for burst exposure, None for continuous.
    """
    wb_scale = wb_scale or {}
    y_basal = Y_BASAL if y_basal is None else y_basal
    lam = C0 / (FREQ * np.sqrt(TISSUE["skin95"][0]))
    xc = tissue_mesh(ph, lam / h_skin_frac, forced=[y_basal])
    xf = refine(xc, rf)
    P = prolongation(xc, xf)
    Q = make_Q(ph, S_inc)

    Kf, Mf, bf, _ = assemble(ph, xf, Q, hc, wb_scale)
    Af = (Kf + Mf / dt).tocsc()
    # exact Galerkin projection onto the coarse space
    Ac = (P.T @ Af @ P).tocsc()
    Mc = (P.T @ Mf @ P).tocsc()
    bc = P.T @ bf
    nc, nf = len(xc), len(xf)
    fc, ff = slice(0, nc - 1), slice(0, nf - 1)
    lu_c = spl.splu(Ac[fc, fc].tocsc())
    lu_f = spl.splu(Af[ff, ff].tocsc()) if certify else None

    N = int(round(t_end / dt))
    tt = np.arange(N + 1) * dt
    on = np.ones(N + 1, dtype=bool)
    if duty is not None:
        on = (tt % (duty[0] + duty[1])) < duty[0]

    U = np.zeros((N + 1, nc))
    Mcdt = (Mc / dt).tocsr()
    for n in range(1, N + 1):
        rhs = Mcdt @ U[n - 1] + (bc if on[n] else 0.0)
        U[n, : nc - 1] = lu_c.solve(rhs[: nc - 1])

    i_surf_c, i_surf_f = 0, 0
    i_bas_c = int(np.argmin(np.abs(xc - (xc[0] + y_basal))))
    i_bas_f = int(np.argmin(np.abs(xf - (xc[0] + y_basal))))
    Tb = baseline(ph, xc, hc, T_air, wb_scale)
    out = dict(t=tt, xc=xc, dT_surf=U[:, i_surf_c], dT_bas=U[:, i_bas_c],
               Tb_surf=Tb[i_surf_c], Tb_bas=Tb[i_bas_c], U=U, Tb=Tb, on=on,
               B_surf=np.zeros(N + 1), B_bas=np.zeros(N + 1))
    if not certify:
        return out

    # ---- fine-space residual norms
    Mfdt = (Mf / dt).tocsr()
    rho = np.zeros(N + 1)
    Uf_prev = P @ U[0]
    for n in range(1, N + 1):
        Uf = P @ U[n]
        Rn = Mfdt @ Uf_prev + (bf if on[n] else 0.0) - Af @ Uf
        Rn[nf - 1] = 0.0
        rho[n] = np.sqrt(max(Rn[ff] @ lu_f.solve(Rn[ff]), 0.0))
        Uf_prev = Uf

    # ---- adjoint sequences: ||zeta - I_h zeta||_A
    idx_c_in_f = np.searchsorted(xf, xc)
    cseq = {}
    for key, idx in (("surf", i_surf_f), ("basal", i_bas_f)):
        g = np.zeros(nf); g[idx] = 1.0
        z = np.zeros(nf); z[ff] = lu_f.solve(g[ff])
        c = np.zeros(N)
        for j in range(N):
            w = z - P @ z[idx_c_in_f]
            c[j] = np.sqrt(max(w @ (Af @ w), 0.0))
            rhs = Mfdt @ z; rhs[nf - 1] = 0.0
            z = np.zeros(nf); z[ff] = lu_f.solve(rhs[ff])
        cseq[key] = c

    for key, name in (("surf", "B_surf"), ("basal", "B_bas")):
        c = cseq[key]; B = np.zeros(N + 1)
        for m in range(1, N + 1):
            B[m] = c[:m] @ rho[m:0:-1]
        out[name] = B
    return out


# ----------------------------------------------------------------------------
# endpoints, as enclosures
# ----------------------------------------------------------------------------
def _first_crossing(t, y, level):
    idx = np.nonzero(y >= level)[0]
    if len(idx) == 0:
        return np.inf
    i = idx[0]
    if i == 0:
        return t[0]
    return t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1])


def omega(t, T_celsius):
    """Cumulative Henriques-Moritz damage integral."""
    rate = HM_P * np.exp(-HM_DE / (R_GAS * (T_celsius + 273.15)))
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])


def endpoints(res, omega_crit=1.0, T_pain=None):
    T_pain = T_PAIN if T_pain is None else T_pain
    t = res["t"]
    Ts = res["Tb_surf"] + res["dT_surf"]; Tb = res["Tb_bas"] + res["dT_bas"]
    Ts_lo, Ts_hi = Ts - res["B_surf"], Ts + res["B_surf"]
    Tb_lo, Tb_hi = Tb - res["B_bas"], Tb + res["B_bas"]
    tp_lo = _first_crossing(t, Ts_hi, T_pain)      # hottest -> earliest pain
    tp_hi = _first_crossing(t, Ts_lo, T_pain)
    tb_lo = _first_crossing(t, omega(t, Tb_hi), omega_crit)
    tb_hi = _first_crossing(t, omega(t, Tb_lo), omega_crit)
    return dict(t_pain=(tp_lo, tp_hi), t_burn=(tb_lo, tb_hi),
                window=(tb_lo - tp_hi, tb_hi - tp_lo),
                R=(tb_lo / tp_hi, tb_hi / tp_lo),
                Ts=Ts, Ts_lo=Ts_lo, Ts_hi=Ts_hi, Tb=Tb, Tb_lo=Tb_lo, Tb_hi=Tb_hi)
