"""Verification des references du manuscrit ADS 95 GHz (article 35) contre
Crossref et PubMed.

Chaque reference porte son identifiant canonique. Le script le resout et affiche
les metadonnees de la source, a comparer avec build_manuscript.js. Il ne corrige
rien : la reconciliation reste manuelle, un mauvais appariement etant plus
dangereux qu'une metadonnee manquante.

  DOI      -> Crossref
  PMID     -> PubMed (references anterieures a l'indexation Crossref)
  CLASSIC  -> hors base (norme, ouvrage, revue de 1947) : verification manuelle,
              la valeur numerique qui en est tiree doit AUSSI etre citee depuis
              une source moderne indexee.

Lancer : python3 verify_refs.py [numero ...]
"""
import json, sys, time, urllib.parse, urllib.request

UA = {"User-Agent": "refcheck/1.0 (mailto:hakeim.talleb@sorbonne-universite.fr)"}

REFS = [
    # --- millimetre-wave dosimetry and skin heating ---------------------------
    (1,  "DOI", "10.1097/00004032-200003000-00003", "Walters 2000, pain threshold 43.9 C at 94 GHz"),
    (2,  "DOI", "10.1109/22.884202",                "Mason 2000, MMW skin thermal model"),
    (3,  "DOI", "10.1097/00004032-200002000-00006", "Ryan 2000, MMW occupational surface heating"),
    (4,  "DOI", "10.1097/hp.0000000000000571",      "Foster 2016, thermal response review"),
    (5,  "DOI", "10.1097/hp.0000000000000671",      "Foster 2017, thermal modelling for limits"),
    (6,  "DOI", "10.1097/hp.0000000000001447",      "Foster 2021, time-temperature thresholds >6 GHz"),
    (7,  "DOI", "10.1097/hp.0000000000000854",      "Foster 2018, heating factor"),
    (8,  "DOI", "10.1109/access.2020.3008322",      "Foster 2020, transient response to pulsed MMW"),
    (9,  "DOI", "10.1002/bem.22110",                "Ziskin 2018, tissue models above 6 GHz"),
    (10, "DOI", "10.1088/0031-9155/59/16/4739",     "Sasaki 2014, skin permittivity 0.5-110 GHz"),
    (11, "DOI", "10.1088/1361-6560/aa81fc",         "Sasaki 2017, skin exposure 10 GHz-1 THz"),
    (12, "DOI", "10.1002/bem.20308",                "Alekseev 2007, skin permittivity by MMW reflection"),
    (13, "DOI", "10.1002/bem.20444",                "Alekseev 2009, blood flow and MMW skin temperature"),
    (14, "DOI", "10.1109/tmtt.1986.1133316",        "Gandhi 1986, MMW absorption by humans"),
    (15, "DOI", "10.1017/s1759078711000122",        "Zhadobov 2011, MMW interactions review"),
    (16, "DOI", "10.1088/1361-6560/aa81fe",         "Laakso 2017, pulsed fields 6-100 GHz"),
    (17, "DOI", "10.1088/0031-9155/55/16/003",      "Kanezaki 2010, parameter variation, 1D MMW model"),
    (18, "DOI", "10.1088/0031-9155/56/23/008",      "Laakso 2011, dominant factors in temperature rise"),
    (19, "DOI", "10.1186/s12938-017-0432-x",        "Kodera 2018, thermoregulation, brain and skin"),
    (20, "DOI", "10.1088/1361-6560/aa5f21",         "Hashimoto 2017, averaging area for IPD"),
    (21, "DOI", "10.1088/1361-6560/ac994d",         "Morimoto 2022, averaging-area shape"),
    (22, "DOI", "10.1515/reveh-2020-0056",          "Leszczynski 2020, MMW effects on skin cells"),
    (23, "DOI", "10.1109/tps.2006.878996",          "Stewart 2006, prolonged MMW skin heating and injury"),
    (24, "DOI", "10.3390/electronics14153061",      "Wang 2025, oblique-incidence skin heating"),
    (25, "DOI", "10.1088/1361-6560/aa5251",         "Morimoto 2017, thermal time constants 1-30 GHz"),
    # --- directed-energy systems and crowd-control injury ---------------------
    (26, "DOI", "10.1088/2057-1976/ad488e",         "Parker 2024, swine thermal damage at 95 GHz"),
    (27, "DOI", "10.1097/hp.0000000000001216",      "Parker 2020, 35 and 94 GHz non-human primate eye"),
    (28, "DOI", "10.1093/milmed/usaa277",           "Iyoho 2021, burn probability from a DE source"),
    (29, "DOI", "10.7205/milmed-d-16-00235",        "Iyoho 2017, probabilistic dose-response burn model"),
    (30, "DOI", "10.21236/ada501865",               "LeVine 2009, Active Denial System report"),
    (31, "DOI", "10.1057/9780230233980_6",          "Davison 2009, directed energy weapons"),
    (32, "DOI", "10.1136/bmjopen-2017-018154",      "Haar 2017, kinetic impact projectile injuries"),
    (33, "DOI", "10.1186/s12889-017-4814-6",        "Haar 2017, chemical irritant injuries"),
    (34, "DOI", "10.1017/9781108887977.005",        "Guidelines on less-lethal weapons, CUP 2021"),
    # --- exposure limits ------------------------------------------------------
    (35, "DOI", "10.1097/hp.0000000000001210",      "ICNIRP 2020 guidelines"),
    (36, "CLASSIC", "IEEE Std C95.1-2019",          "IEEE safety levels 0 Hz-300 GHz"),
    # --- bioheat transfer and thermal damage ---------------------------------
    (37, "DOI", "10.1152/jappl.1998.85.1.5",        "Pennes 1948 (1998 reprint), bioheat equation"),
    (38, "DOI", "10.1152/jappl.1998.85.1.35",       "Wissler 1998, Pennes revisited"),
    (39, "PMID", "19970945",                        "Henriques 1947 I, heat conduction in skin"),
    (40, "PMID", "19970955",                        "Moritz 1947 II, time and surface temperature"),
    (41, "CLASSIC", "Henriques FC. Arch Pathol 1947;43:489-502",
                                                    "Studies of thermal injury V, Arrhenius rate constants. "
                                                    "Valeurs P et dE reprises de [43] et [44], indexes."),
    (42, "DOI", "10.21236/ad0659973",               "Weaver 1967, mathematical model of irradiated skin"),
    (43, "DOI", "10.1016/s0065-2717(08)70345-9",    "Diller 1992, bioheat processes, tabulates P and dE"),
    (44, "DOI", "10.1115/1.3124646",                "Xu 2009, skin bioheat review, tabulates P and dE"),
    (45, "DOI", "10.1016/0360-3016(84)90379-1",     "Sapareto 1984, thermal dose CEM43"),
    (46, "DOI", "10.1007/s00330-013-2825-y",        "van Rhoon 2013, CEM43 thresholds"),
    (47, "DOI", "10.3109/02656736.2010.534527",     "Yarmolenko 2011, thermal damage thresholds"),
    # --- skin structure and nociception --------------------------------------
    (48, "DOI", "10.1080/00015550310015419",        "Sandby-Moller 2003, epidermal thickness by site"),
    (49, "DOI", "10.1111/j.1365-2133.1973.tb03007.x", "Whitton 1973, thickness of the epidermis"),
    (50, "DOI", "10.1088/0031-9155/41/11/002",      "Gabriel 1996 II, tissue dielectric properties"),
    (51, "DOI", "10.1038/39807",                    "Caterina 1997, TRPV1 heat-activated channel"),
    (52, "DOI", "10.1113/jphysiol.1995.sp020766",   "Tillman 1995, C-fibre nociceptor depth and threshold"),
    (53, "DOI", "10.1002/(sici)1521-186x(1997)18:6<403::aid-bem1>3.3.co;2-g",
                                                    "Blick 1997, warmth sensation thresholds"),
    (64, "DOI", "10.1103/PhysRevE.75.046109",     "Helbing 2007, crowd-disaster velocities"),
    (65, "DOI", "10.1007/978-3-030-55973-1_7",    "Duives 2020, pedestrian fundamental diagram"),
    # --- certified numerics ---------------------------------------------------
    (54, "DOI", "10.1090/qam/25902",                "Prager 1947, hypercircle"),
    (55, "DOI", "10.1017/s0962492901000010",        "Becker 2001, DWR"),
    (56, "DOI", "10.1016/s0045-7825(98)00343-0",    "Prudhomme 1999, goal-oriented pointwise control"),
    (57, "CLASSIC", "Ainsworth M, Oden JT. A posteriori error estimation in finite element analysis. Wiley; 2000",
                                                    "ouvrage de reference"),
    (58, "DOI", "10.1137/0728003",                  "Eriksson 1991, adaptive FEM for parabolic problems"),
    (59, "DOI", "10.1007/s10092-003-0073-2",        "Verfurth 2003, a posteriori for the heat equation"),
    (60, "DOI", "10.1137/060648994",                "Meidner 2007, adaptive space-time FEM"),
    (61, "DOI", "10.1137/130950100",                "Ern 2015, equilibrated flux, p-robust"),
    (62, "DOI", "10.1007/bf02673600",               "Repin 2000, functional a posteriori estimates"),
    (63, "DOI", "10.1109/20.497501",                "Remacle 1996, constitutive relation error"),
]


def fetch(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25))


def by_doi(doi):
    it = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
    au = it.get("author") or []
    names = ", ".join((a.get("family", "?") + " " +
                       "".join(p[0] for p in (a.get("given") or "").split()))
                      for a in au[:4]) or "(collective)"
    if len(au) > 4:
        names += ", et al."
    y = it.get("issued", {}).get("date-parts", [[None]])[0][0]
    ct = (it.get("container-title") or [""])[0].replace("&amp;", "&")
    return (f"{names} ({y}) {it.get('title',[''])[0]}. {ct} "
            f"{it.get('volume','')}({it.get('issue','')}):{it.get('page','')}")


def by_pmid(pmid):
    s = fetch("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
              f"?db=pubmed&retmode=json&id={pmid}")["result"][pmid]
    return (f"{s.get('sortfirstauthor')} ({s.get('pubdate')}) {s.get('title')} "
            f"{s.get('source')} {s.get('volume')}({s.get('issue')}):{s.get('pages')}")


def main():
    want = set(int(a) for a in sys.argv[1:]) or None
    n_ok = n_bad = n_manual = 0
    for num, kind, ident, note in REFS:
        if want and num not in want:
            continue
        if kind == "CLASSIC":
            print(f"[{num:2d}] MANUAL  {ident}\n           -> {note}")
            n_manual += 1
            continue
        try:
            meta = by_doi(ident) if kind == "DOI" else by_pmid(ident)
            print(f"[{num:2d}] OK      {meta}\n           -> {note}")
            n_ok += 1
        except Exception as exc:
            print(f"[{num:2d}] FAIL    {ident} : {exc}")
            n_bad += 1
        time.sleep(0.08)
    print(f"\n{n_ok} resolues, {n_manual} a verifier a la main, {n_bad} en echec.")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
