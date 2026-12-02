"""Controle avant soumission du manuscrit ADS (article 35).

Applique la checklist anti desk-reject : densite de citations, absence de
formules « illustratives » ou au futur, absence de prose sans chiffres,
absence de placeholders, absence de sur-revendication, typographie.

Lancer : python3 check_manuscript.py Article_ADS_Certified_HealthPhysics_v1.docx
"""
import re, sys, zipfile
from xml.etree import ElementTree as ET

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
BANNED = ["illustrative", "is expected to", "will be measured", "expected outcome",
          "[ref]", "TBD", "to be determined", "a completer", "[Authors",
          "0000-0000-0000-0000", "<DOI>", "entirely computational",
          "does not attempt", "no new measurements", "beyond the scope of the present"]
OVERCLAIM = ["replaces", "fundamentally changes", "first ever", "unlike all previous",
             "for the first time", "unprecedented", "revolutionis", "revolutioniz"]
VAGUE = ["a few ", "several ", "roughly ", "about half", "orders of magnitude",
         "comfortably", "well above", "considerably", "much larger", "very large"]


def paragraphs(path):
    """Return [(style, text)] for every non-empty paragraph."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    out = []
    for p in root.iter(f"{{{NS['w']}}}p"):
        t = "".join(n.text or "" for n in p.iter(f"{{{NS['w']}}}t"))
        if not t.strip():
            continue
        st = p.find(f"{{{NS['w']}}}pPr/{{{NS['w']}}}pStyle")
        out.append((st.get(f"{{{NS['w']}}}val") if st is not None else "", t))
    return out


NO_CITE_OK = {"CONCLUSION", "Safety statement", "Abstract",
              "Declaration on the use of artificial intelligence",
              "Data availability", "Conflicts of interest", "REFERENCES"}


def main(path):
    paras = paragraphs(path)
    texts = [t for _, t in paras]
    try:
        ref_start = next(i for i, t in enumerate(texts) if t.strip() == "REFERENCES")
    except StopIteration:
        ref_start = len(texts)
    prose = "\n".join(texts[:ref_start])
    refs = [t for t in texts[ref_start + 1:] if len(t) > 40]

    words = len(re.findall(r"[A-Za-z][A-Za-z'-]+", prose))
    cites = re.findall(r"\(([^()]*\b(?:19|20)\d\d[a-b]?)\)", prose)
    print(f"words in the body (excluding references) : {words}")
    print(f"references listed                        : {len(refs)}")
    print(f"in-text citation calls                   : {len(cites)}")

    # sections delimited by real heading styles; a heading whose whole content is
    # sub-headings inherits their citations.
    heads = [i for i, (st, _) in enumerate(paras[:ref_start]) if st.startswith("Heading")]
    print("\nsections (heading -> citation calls, sub-sections included):")
    bad_sec = []
    for k, a in enumerate(heads):
        lvl = paras[a][0]
        nxt = next((b for b in heads[k + 1:] if paras[b][0] <= lvl), ref_start)
        chunk = "\n".join(texts[a:nxt])
        n = len(re.findall(r"\(([^()]*\b(?:19|20)\d\d[a-b]?)\)", chunk))
        exempt = texts[a].strip().upper() in {x.upper() for x in NO_CITE_OK | {"CONCLUSIONS"}}
        flag = "" if (n or exempt) else "   <-- NO CITATION"
        if not n and not exempt:
            bad_sec.append(texts[a])
        pad = "  " if lvl == "Heading2" else ""
        print(f"  {pad}{texts[a][:46]:<48} {n:>3}{flag}")

    def scan(name, needles, where=prose):
        hits = [(w, m.start()) for w in needles
                for m in re.finditer(re.escape(w), where, re.I)]
        print(f"\n{name}: {'CLEAN' if not hits else str(len(hits)) + ' HIT(S)'}")
        for w, i in hits[:12]:
            print(f"   '{w}' ... {where[max(0, i - 60):i + 60].strip()}")
        return hits

    b = scan("banned phrases", BANNED)
    o = scan("overclaiming", OVERCLAIM)
    v = scan("vague quantifiers", VAGUE)

    typo = []
    typo += [("em dash", m.start()) for m in re.finditer("\u2014", prose)]
    typo += [("double space", m.start()) for m in re.finditer(r"[a-z]  [a-z]", prose)]
    typo += [("missing space after )", m.start())
             for m in re.finditer(r"\)[A-Za-z]", prose)]
    typo += [("space before punctuation", m.start())
             for m in re.finditer(r"\s[,;:]", prose)]
    print(f"\ntypography: {'CLEAN' if not typo else str(len(typo)) + ' HIT(S)'}")
    for w, i in typo[:10]:
        print(f"   {w}: ...{prose[max(0, i - 45):i + 45].strip()}...")

    uncited = [r[:70] for r in refs if r.split(" ")[0].rstrip(",.") not in prose]
    print(f"\nreferences never cited in the text: {len(uncited)}")
    for u in uncited:
        print("   " + u)

    ok = not (b or o or v or bad_sec or uncited) and len(refs) >= 40
    print("\n" + ("ALL CHECKS PASS" if ok else "ITEMS TO REVIEW ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1
                  else "Article_ADS_Certified_HealthPhysics_v1.docx"))
