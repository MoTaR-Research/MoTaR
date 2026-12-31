"""Print-accurate SVG renderer for Fig. 2. Optional icons are independent of data layers."""
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
import os
import re
import sys
import zlib

from fontTools import subset
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "pipeline" / "fig_pipeline.svg"
OUT = Path(os.environ.get("MOTAR_FIGURES", HERE.parent / "build" / "figures"))
FONT = Path(
    os.environ.get("TIMES_NEW_ROMAN", "/System/Library/Fonts/Supplemental/Times New Roman.ttf")
)
num = lambda v: f"{v:.4f}".rstrip("0").rstrip(".") or "0"


def rgb(color):
    return " ".join(num(int(color[i : i + 2], 16) / 255) for i in (1, 3, 5))


def shapes(tree, height):
    """PDF operators for every path, in drawing order."""
    for e in tree.findall(".//{*}path"):
        d, fill, stroke = e.get("d"), e.get("fill", "none"), e.get("stroke", "none")
        if re.search(r"[^MLZ0-9. \-]", d):
            raise ValueError("only straight segments are supported: " + e.get("id"))
        points = re.findall(r"([ML])(-?[\d.]+) (-?[\d.]+)", d)
        yield "q 1 j 1 J"
        if fill != "none":
            yield rgb(fill) + " rg"
        if stroke != "none":
            yield f"{rgb(stroke)} RG {num(float(e.get('stroke-width')))} w"
        if e.get("stroke-dasharray"):
            yield f"[{e.get('stroke-dasharray')}] 0 d"
        yield " ".join(
            f"{num(float(x))} {num(height - float(y))} {'m' if k == 'M' else 'l'}"
            for k, x, y in points
        )
        close = "h " if d.endswith("Z") else ""
        yield (
            close
            + {(1, 1): "B", (1, 0): "f", (0, 1): "S"}[(fill != "none", stroke != "none")]
            + " Q"
        )


def embed(text):
    """Subset the font to the used characters. Return its bytes, glyph ids, widths and metrics."""
    options = subset.Options(
        notdef_outline=True,
        glyph_names=False,
        hinting=True,
        layout_features=[],
        recalc_timestamp=False,
    )
    options.drop_tables += ["DSIG", "GSUB", "GPOS", "GDEF", "kern"]
    font = TTFont(FONT, recalcTimestamp=False)
    if font["name"].getDebugName(6) != "TimesNewRomanPSMT":
        raise ValueError("Figure 2 needs Times New Roman, regular")
    tool = subset.Subsetter(options)
    tool.populate(text=text)
    tool.subset(font)
    stream = BytesIO()
    font.save(stream)
    font = TTFont(BytesIO(stream.getvalue()))
    cmap, unit = font.getBestCmap(), 1000 / font["head"].unitsPerEm
    gid = {ch: font.getGlyphID(cmap[ord(ch)]) for ch in sorted(set(text))}
    width = {ch: font["hmtx"][cmap[ord(ch)]][0] * unit for ch in gid}
    head, hhea = font["head"], font["hhea"]
    box = " ".join(num(v * unit) for v in (head.xMin, head.yMin, head.xMax, head.yMax))
    return stream.getvalue(), gid, width, box, num(hhea.ascent * unit), num(hhea.descent * unit)


sys.path.insert(0,str(HERE/"pipeline"))
"""Exact coordinates of the recorded observations, reconstructed from released summary fields."""
def measured_layout(tree):
    import example as ex
    import numpy as np
    # All numeric labels are looked up from the display inputs. Allow for a changed
    # input only if it is represented by the editable file and its connectors as well.
    targets=ex.labels()
    targets['ribbons']=[f"{len(ex.WORDS)} of {ex.N} positions","√mass","p(y)","1","2","3–5","6–20","21+"]
    targets['values']=["r","m","φ","H²"]
    targets['masses']=ex.p_labels()
    targets['model']=['One pass']+targets['model']
    for module,expected in targets.items():
        texts=tree.findall(".//{*}g[@id='text-"+module+"']/{*}text")
        if not texts or [t.text for t in texts]!=expected:
            raise ValueError((module,'SVG or input changed; rebuild the paired drawing', [t.text for t in texts],expected))
        for t,s in zip(texts,expected):t.text=s
    p,lo,high,_=ex.rows();v=ex.values()
    widths={"r":(157.9,4.62),"mode":(171.6,4.62),"tail":(185.6,4.62),"weight":(194.85,9.45)}
    probabilities,observed=ex.ranks()
    def seq(e):return np.array([(float(x),float(y)) for x,y in re.findall(r"[ML](-?[0-9.]+) (-?[0-9.]+)",e.get("d"))])
    def check(e,x,w):
        xy=seq(e)
        np.testing.assert_allclose([xy[:,0].min(),xy[:,0].max()],[x,x+w],rtol=0,atol=.000055)
        # Keep exact measured endpoints at the four-decimal precision of the vector source.
        xx=[x,x+w,x+w,x]
        assert len(xy)==4 and np.allclose(xy[:,0],xx,rtol=0,atol=.000055)
        e.set("d","M"+" L".join(f"{vx:.4f} {vy:.4f}"for vx,vy in zip(xx,xy[:,1]))+" Z")
    cells=bars=0
    for path in tree.findall(".//{*}path"):
        if path.get("data-mass"):
            i,j=map(int,path.get("data-mass").split(","))
            measured=13.55*np.sqrt(probabilities[i,j])
            base=15.5+ex.P_ROWS[i]+6.70
            x=87.62+8.08*j
            xy=seq(path)
            exact=np.array([(x,base-measured),(x+5.65,base-measured),(x+5.65,base),(x,base)])
            np.testing.assert_allclose(xy,exact,rtol=0,atol=.000055)
            path.set("d","M"+" L".join(f"{px:.4f} {py:.4f}" for px,py in exact)+" Z")
            cells+=1
        if path.get("data-value"):
            k,i=path.get("data-value").split(",")
            x,span=widths[k];val=span*v[k][int(i)]/np.abs(v[k]).max()
            check(path,min(x,x+val),abs(val));bars+=1
    assert cells==probabilities.size and bars==16
    markers=[q for q in tree.findall(".//{*}g[@id='paths-masses']/{*}path") if len(seq(q))==3]
    assert len(markers)==len(ex.WORDS)
    for i,marker in enumerate(markers):
        np.testing.assert_allclose(seq(marker)[0,0],87.62+8.08*observed[i]+5.65/2+.65,rtol=0,atol=.000055)

# Embed each image once, keeping arbitrary repetitions on separate SVG layers.
def icons(tree,vector,H):
    if vector:return {},[]
    from PIL import Image
    import example
    ops={};layers=[];index={}
    for layer,file,x,y,w,h in example.slots():
        part=tree.find(".//{*}g[@id='paths-"+layer+"']")
        assert part is not None and len(part)
        if file not in index:
            index[file]=len(layers)
            with Image.open(HERE/'pipeline'/file)as raw:
                assert raw.mode=='RGBA'
                W0,H0=raw.size
                assert abs(W0/H0-w/h)<.002
                red,green,blue,alpha=raw.split()
                layers.append((W0,H0,Image.merge("RGB",(red,green,blue)).tobytes(),alpha.tobytes()))
        ops[layer]=f"q {w} 0 0 {h} {x} {H-y-h:.5f} cm /Icon{index[file]} Do Q"
    return ops,layers


def render(source=SOURCE,vector=False):
    tree = ET.parse(source).getroot()
    _, _, W, H = map(float, tree.get("viewBox").split())
    measured_layout(tree)
    extra_ops,layers=icons(tree,vector,H)
    xobjects = "/XObject << "+" ".join(f"/Icon{i} {10+2*i} 0 R" for i in range(len(layers)))+" >>"
    group = tree.find("./{*}g[@id='labels']")
    size, labels = float(group.get("font-size")), tree.findall(".//{*}text")
    data, gid, width, box, up, down = embed("".join(t.text for t in labels))
    ops = []
    for layer in tree.find("./{*}g[@id='geometry']"):
        k=layer.get("id").split("-",1)[1]
        if k in extra_ops:ops.append(extra_ops[k])
        else:ops.extend(shapes(layer,H))
    ops.append("BT")
    for t in labels:
        code = "".join(f"{gid[ch]:04X}" for ch in t.text)
        ops.append(
            f"{rgb(t.get('fill'))} rg /F1 {num(size)} Tf 1 0 0 1 {num(float(t.get('x')))} {num(H - float(t.get('y')))} Tm <{code}> Tj"
        )
    content = "\n".join(ops + ["ET"]).encode()
    name = "/MOTARF+TimesNewRomanPSMT"
    pairs = "\n".join(f"<{g:04X}> <{ord(ch):04X}>" for ch, g in gid.items())
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapType 2 def /CMapName /U def\n"
        "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(gid)} beginbfchar\n{pairs}\nendbfchar endcmap end end"
    ).encode()
    widths = " ".join(
        f"{g} [{num(width[ch])}]" for ch, g in sorted(gid.items(), key=lambda kv: kv[1])
    )

    def stream(body, extra=""):
        packed = zlib.compress(body, 9)
        return (
            f"<< /Length {len(packed)} /Filter /FlateDecode {extra}>>\nstream\n".encode()
            + packed
            + b"\nendstream"
        )

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {num(W)} {num(H)}] /Contents 4 0 R "
            f"/Resources << /Font << /F1 5 0 R >> {xobjects} >> >>"
        ).encode(),
        stream(content),
        f"<< /Type /Font /Subtype /Type0 /BaseFont {name} /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>".encode(),
        (
            f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont {name} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
            f"/Supplement 0 >> /FontDescriptor 7 0 R /CIDToGIDMap /Identity /W [{widths}] >>"
        ).encode(),
        (
            f"<< /Type /FontDescriptor /FontName {name} /Flags 4 /FontBBox [{box}] /ItalicAngle 0 /Ascent {up} /Descent {down} "
            "/CapHeight 662 /StemV 82 /FontFile2 8 0 R >>"
        ).encode(),
        stream(data, f"/Length1 {len(data)} "),
        stream(cmap),
    ]
    for W0,H0,col,alpha in layers:
        spec=f"/Type /XObject /Subtype /Image /Width {W0} /Height {H0} /BitsPerComponent 8"
        objects.append(stream(col, spec+f" /ColorSpace /DeviceRGB /SMask {len(objects)+2} 0 R "))
        objects.append(stream(alpha, spec+" /ColorSpace /DeviceGray "))
    pdf, offsets = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    table = "".join(f"{o:010d} 00000 n \n" for o in offsets)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF\n".encode()
    return pdf, (W, H, len(labels), size)


if __name__=='__main__':
    vector='--vector' in sys.argv
    pdf,(w,h,count,size)=render(vector=vector)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT / 'fig_pipeline.pdf').write_bytes(pdf)
    print(f"fig_pipeline: {w:.1f} x {h:.1f} bp, {count} labels at {size} bp")
