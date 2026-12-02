"""
Health Physics production versions of the figures (revision of HPJ-D-26-00154).

The journal asks for figures as separate files with no caption on the figure
itself. This wrapper re-renders every figure of make_figures.py with the panel
titles removed (the captions carry that text), adds (a), (b), ... panel letters
to multi-panel figures, and writes each one as a 600 dpi LZW-compressed TIFF next
to the usual PNG.

Run:  python3 ads_run.py && python3 ads_torso.py && python3 ads_limits.py \
      && python3 ads_threshold.py && python3 make_figures_hpj.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.axes
import matplotlib.figure
import matplotlib.text
import matplotlib.ticker
import make_figures as MF

matplotlib.axes.Axes.set_title = lambda self, *a, **k: None
matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
_save = matplotlib.figure.Figure.savefig


def _panels(fig):
    """Data axes of a figure in reading order, colour bars excluded."""
    axs = [a for a in fig.axes if a.get_label() != "<colorbar>"
           and not hasattr(a, "_colorbar")]
    return sorted(axs, key=lambda a: (-round(a.get_position().y1, 2), a.get_position().x0))


# HPS house style inside the artwork: °C closed up, true ×, US spelling, W cm⁻².
_SUBS = [(" $^\\circ$C", "°C"), ("$^\\circ$C", "°C"), (" x 0.1", " × 0.1"),
         ("W/cm2", "W cm$^{-2}$"), ("unpolarised", "unpolarized")]
# Log axes in W cm⁻² read better as plain numbers than as 6 × 10⁻¹.
_MINOR_LABELS = {0.5, 2.0, 3.0, 5.0, 20.0}


def _plain(v, _pos=None):
    return f"{v:g}"


def _plain_minor(v, _pos=None):
    return f"{v:g}" if any(abs(v - m) < 1e-9 for m in _MINOR_LABELS) else ""


def _house_style(fig, axs):
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text()
        for a, b in _SUBS:
            s = s.replace(a, b)
        t.set_text(s)
        # Fig. 8(b): pull the two crowded labels clear of their neighbours.
        if isinstance(t, matplotlib.text.Annotation) and s in ("S = 3.0 W cm$^{-2}$",
                                                               "perfusion 0"):
            t.set_position((-4, 3) if s.startswith("S") else (-4, -8))
            t.set_horizontalalignment("right")
    for ax in axs:
        for axis in (ax.xaxis, ax.yaxis):      # categorical tick labels are fixed strings
            old = [t.get_text() for t in axis.get_ticklabels()]
            new = list(old)
            for a, b in _SUBS:
                new = [x.replace(a, b) for x in new]
            if new != old:
                axis.set_ticks(axis.get_ticklocs(), new)
        lo, hi = ax.get_xlim()
        if ax.get_xscale() == "log" and 0.2 < lo and hi < 50:
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_plain))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(_plain_minor))
            size = ax.xaxis.get_major_ticks()[0].label1.get_fontsize()
            ax.tick_params(axis="x", which="minor", labelsize=size)
    if len(axs) > 1:
        fig.tight_layout()


def savefig_hpj(fig, fname, *a, **k):
    axs = _panels(fig)
    _house_style(fig, axs)
    if len(axs) > 1:
        for i, ax in enumerate(axs):
            ax.text(-0.02, 1.03, f"({chr(97 + i)})", transform=ax.transAxes,
                    fontsize=10, fontweight="bold", ha="right", va="bottom")
    _save(fig, fname, *a, **k)
    tif = str(fname).rsplit(".", 1)[0] + ".tif"
    _save(fig, tif, dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"})


matplotlib.figure.Figure.savefig = savefig_hpj

if __name__ == "__main__":
    for f in (MF.fig1, MF.fig2, MF.fig3, MF.fig4, MF.fig5, MF.fig6, MF.fig7,
              MF.fig8, MF.fig9, MF.fig10, MF.fig11):
        f(); print(f"  {f.__name__} done")
