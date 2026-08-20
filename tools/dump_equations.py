"""Rend chaque equation OMML du .docx en une forme lineaire lisible.

Sert a verifier la STRUCTURE des equations sans ouvrir Word : une boite vide,
un indice attache au mauvais symbole ou un exposant orphelin se voient
immediatement dans la sortie.

Lancer : python3 dump_equations.py [fichier.docx]
"""
import sys, zipfile
from xml.etree import ElementTree as ET

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def q(node):
    """Linearise un noeud OMML."""
    tag = node.tag.split("}")[-1]
    kids = list(node)

    def sub_of(name):
        el = node.find(f"{{{M}}}{name}")
        return "".join(q(c) for c in el) if el is not None else ""

    if tag == "t":
        return node.text or ""
    if tag == "r":
        return "".join(q(c) for c in kids)
    if tag == "f":
        return f"({sub_of('num')})/({sub_of('den')})"
    if tag == "sSub":
        return f"{sub_of('e')}_[{sub_of('sub')}]"
    if tag == "sSup":
        return f"{sub_of('e')}^[{sub_of('sup')}]"
    if tag == "sSubSup":
        return f"{sub_of('e')}_[{sub_of('sub')}]^[{sub_of('sup')}]"
    if tag == "d":
        return f"({sub_of('e')})"
    if tag == "nary":
        pr = node.find(f"{{{M}}}naryPr")
        ch = "?"
        if pr is not None:
            c = pr.find(f"{{{M}}}chr")
            ch = c.get(f"{{{M}}}val") if c is not None else "∫"
        return f"{ch}_[{sub_of('sub')}]^[{sub_of('sup')}]{{{sub_of('e')}}}"
    return "".join(q(c) for c in kids)


def main(path):
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    eqs = list(root.iter(f"{{{M}}}oMath"))
    print(f"{len(eqs)} equations\n")
    bad = 0
    for i, e in enumerate(eqs, 1):
        line = "".join(q(c) for c in e)
        empty = "[]" in line or "()" in line or "{}" in line
        if empty:
            bad += 1
        print(f"({i}) {line}" + ("     <-- EMPTY SLOT" if empty else ""))
    print(f"\n{bad} equation(s) with an empty slot")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1
                  else "Article_ADS_Certified_HealthPhysics_v1.docx"))
