"""
95 GHz skin phantom and absorbed power density (APD).
=====================================================

Millimetre-wave directed-energy systems used for crowd control operate at
95 GHz. The physics is the same one already certified at 26 GHz in
`../apd_certified_poc`, pushed one decade up: the penetration depth in skin
falls to a few tenths of a millimetre, so essentially all transmitted power is
deposited in the epidermis and the upper dermis, and

    APD = transmitted Poynting flux at the surface = P_abs per unit area.

The certified-SAR machinery of `../sar_certified_poc` therefore applies
verbatim, exactly as at 26 GHz.

Dielectric data
---------------
Above ~50 GHz the Gabriel 4-Cole-Cole fit is an extrapolation; the accepted
source is the direct measurement of skin permittivity up to 110 GHz
(Sasaki, Wake, Watanabe). The values below are the ~95 GHz figures of that
class of measurement.

TODO(verify): pin every (eps', eps'') below to a Crossref-verified reference
before the values enter the manuscript. The self-consistency check that the
resulting penetration depth lands on the ~0.36 mm quoted in the open
millimetre-wave literature is printed by this script.
"""
import os, sys, numpy as np
from helmholtz1d import (Phantom, solve_fem, fem_Pabs, interface_mesh,
                         TISSUE, C0, EPS0, MU0)

FREQ = 95e9
W = 2.0 * np.pi * FREQ
ETA0 = np.sqrt(MU0 / EPS0)

# (eps'', imaginary permittivity) at 95 GHz -> sigma = w eps0 eps''
_EPS95 = {                       # (eps', eps'')
    "skin95":   (5.8, 8.0),
    "fat95":    (3.2, 1.6),
    "muscle95": (8.0, 11.0),
}
_RHO = {"skin95": 1109.0, "fat95": 911.0, "muscle95": 1090.0}

for _n, (_er, _ei) in _EPS95.items():
    TISSUE[_n] = (_er, W * EPS0 * _ei, _RHO[_n])

# skin-dominated stack: air / skin 1.5 mm / fat 2 mm / muscle 6 mm / air
ADS_LAYERS = [("air", 0.003), ("skin95", 0.0015), ("fat95", 0.002),
              ("muscle95", 0.006), ("air", 0.003)]


def result_path(name):
    """Results live in results/ in the published repository, in the working
    directory otherwise."""
    return os.path.join("results" if os.path.isdir("results") else ".", name)


def ads_phantom():
    return Phantom(ADS_LAYERS, FREQ)


def incident_Sinc(a_inc=1.0):
    """Incident power density [W/m^2] for a plane wave of amplitude a_inc [V/m]."""
    return a_inc ** 2 / (2.0 * ETA0)


def penetration_depth(name="skin95"):
    """Power-2/e depth 1/alpha [m] (field decays as exp(-alpha y))."""
    er, ei = _EPS95[name]
    alpha = (W / C0) * np.sqrt(er / 2.0) * np.sqrt(np.sqrt(1 + (ei / er) ** 2) - 1)
    return 1.0 / alpha, alpha


if __name__ == "__main__":
    ph = ads_phantom()
    lam_skin = C0 / (FREQ * np.sqrt(_EPS95["skin95"][0]))
    d, alpha = penetration_depth()
    print("=== 95 GHz skin phantom ===")
    print(f"free-space wavelength      : {C0/FREQ*1e3:.3f} mm")
    print(f"wavelength in skin         : {lam_skin*1e3:.3f} mm")
    print(f"skin conductivity          : {TISSUE['skin95'][1]:.1f} S/m")
    print(f"field penetration depth 1/a: {d*1e6:.1f} um   "
          f"(open literature quotes ~360 um)")
    Pex = ph.exact_Pabs()
    Sinc = incident_Sinc()
    print(f"exact APD/S_inc (transmittance) = {Pex/Sinc:.3f}")
    print()
    print(f"{'h_skin[um]':>11} {'nelem':>6} {'APD_fem':>12} {'rel.err':>9}")
    for frac in [10, 20, 40, 80]:
        ht = lam_skin / frac
        x = interface_mesh(ph, ht)
        _, E, _, _ = solve_fem(ph, x=x)
        Pf = fem_Pabs(ph, x, E)
        print(f"{ht*1e6:>11.2f} {len(x)-1:>6} {Pf:>12.4e} "
              f"{abs(Pf-Pex)/abs(Pex)*100:>8.3f}%")
