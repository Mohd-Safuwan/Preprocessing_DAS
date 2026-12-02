"""Revision 1, decision 6(a2): change "534" to "540" in Figure 5 (fig01_workflow.pdf)."""
import argparse
import hashlib
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TP3 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SOURCE = os.path.join(TP3, "16. TECHNICAL PAPER 3", "1. Revision 1", "Revised Manuscript",
                      "fig01_workflow.pdf")
SOURCE_MD5 = "1b03804d74d708fea7124d1d381bd29c"
LOCAL_SRC = "fig01_workflow_submitted.pdf"
OUT = "fig01_workflow_540.pdf"
PAGE_H = 772.5
FLIP = (1, 0, 0, -1, 0, PAGE_H)
DPI = 600
PX = DPI / 72.0

EXP1_RGB = "0.298039 0.388235 0.458824"
CACHE_RGB = "0.258824 0.352941 0.427451"

GLYPHS = {
    "eq": (517, EXP1_RGB, "mlllhmlllhm"),
    "5": (518, EXP1_RGB, "mlllcccclcccccllhm"),
    "3": (519, EXP1_RGB, "mlccclccccccclccccchm"),
    "4": (520, EXP1_RGB, "mllllllllllhmllhm"),
    "s": (521, EXP1_RGB, "mccclcccclccclccchm"),
    "c2a": (400, CACHE_RGB, "mlclccccclcccclclhm"),
    "c0a": (401, CACHE_RGB, "mcccccchmcccchm"),
    "c2b": (403, CACHE_RGB, "mlclccccclcccclclhm"),
    "c2c": (404, CACHE_RGB, "mlclccccclcccclclhm"),
    "c0b": (405, CACHE_RGB, "mcccccchmcccchm"),
    "R2": (793, CACHE_RGB, "mlclcllcccclllhmllccchm"),
    "r2": (794, CACHE_RGB, "mlclccccclcccclclhm"),
    "R3": (796, CACHE_RGB, "mlclcllcccclllhmllccchm"),
    "r3": (797, CACHE_RGB, "mlccclccccccclccccchm"),
    "R4": (799, CACHE_RGB, "mlclcllcccclllhmllccchm"),
    "r4": (800, CACHE_RGB, "mllllllllllhmllhm"),
}
CARD = 453
PANEL = 120


def stream_object(pdf_bytes, num):
    s = pdf_bytes.find(b"\n%d 0 obj" % num) + 1
    k = pdf_bytes.find(b"stream", s) + len(b"stream")
    k += 2 if pdf_bytes[k:k + 2] == b"\r\n" else 1
    e = pdf_bytes.find(b"endstream", k)
    return zlib.decompressobj().decompress(pdf_bytes[k:e])


def mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def apply(m, x, y):
    a, b, c, d, e, f = m
    return x * a + y * c + e, x * b + y * d + f


NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)$")
TOK = re.compile(r"/[^\s/\[\]()<>]+|\[|\]|[-+]?(?:\d+\.?\d*|\.\d+)|[A-Za-z*'\"]+|\S")


def painted_paths(text):
    ctm, stack, fill = (1, 0, 0, 1, 0, 0), [], None
    path, operands, arr, out = [], [], None, []
    for t in TOK.findall(text):
        if t == "[":
            arr = []
            continue
        if t == "]":
            operands.append(arr)
            arr = None
            continue
        if arr is not None:
            arr.append(t)
            continue
        if NUM.match(t) or t.startswith("/"):
            operands.append(t)
            continue
        op, nums = t, [o for o in operands if isinstance(o, str) and NUM.match(o)]
        if op == "q":
            stack.append((ctm, fill))
        elif op == "Q":
            ctm, fill = stack.pop()
        elif op == "cm":
            ctm = mul(tuple(float(v) for v in nums), ctm)
        elif op == "rg":
            fill = " ".join(nums)
        elif op in ("m", "l", "c", "h", "re"):
            path.append((op, nums))
        elif op in ("f", "f*", "S", "s", "B", "B*", "b", "b*", "n"):
            pts = []
            for o, v in path:
                v = [float(x) for x in v]
                pts += [(v[0], v[1]), (v[0] + v[2], v[1] + v[3])] if o == "re" else list(zip(v[0::2], v[1::2]))
            dev = [apply(ctm, x, y) for x, y in pts]
            bbox = None
            if dev:
                xs = [p[0] for p in dev]
                ys = [PAGE_H - p[1] for p in dev]
                bbox = (min(xs), min(ys), max(xs), max(ys))
            out.append(dict(op=op, path=path, fill=fill, ctm=ctm, bbox=bbox))
            path = []
        operands = []
    return out, ctm, len(stack)


def points(p):
    pts = []
    for o, v in p["path"]:
        v = [float(x) for x in v]
        pts += list(zip(v[0::2], v[1::2]))
    return pts


def ops(p):
    return "".join(o for o, _ in p["path"])


def first(p):
    return tuple(float(v) for v in p["path"][0][1][:2])


def scale_fit(ref, p):
    if ops(ref) != ops(p):
        return None
    a, b = points(ref), points(p)
    if len(a) < 6:
        return None
    (ax, ay), (bx, by) = a[0], b[0]
    ra = [(x - ax, y - ay) for x, y in a]
    rb = [(x - bx, y - by) for x, y in b]
    den = sum(x * x + y * y for x, y in ra)
    if den == 0:
        return None
    s = sum(x1 * x2 + y1 * y2 for (x1, y1), (x2, y2) in zip(ra, rb)) / den
    return s, max(math.hypot(x2 - s * x1, y2 - s * y1) for (x1, y1), (x2, y2) in zip(ra, rb))


def path_text(p):
    return " ".join(" ".join(v + [o]) for o, v in p["path"])


def transformed_bbox(p, s, tx, ty):
    pts = [(s * x + tx, s * y + ty) for x, y in points(p)]
    return (min(x for x, _ in pts), min(y for _, y in pts), max(x for x, _ in pts), max(y for _, y in pts))


def overlaps(b1, b2):
    return not (b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1])


def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", help="folder for scratch files (default: a new temp folder)")
    args = ap.parse_args()
    work = args.work or tempfile.mkdtemp(prefix="fig01_540_")
    os.makedirs(work, exist_ok=True)
    check = os.path.join(HERE, "check")
    os.makedirs(check, exist_ok=True)
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    local = os.path.join(HERE, LOCAL_SRC)
    if not os.path.exists(local):
        shutil.copyfile(SOURCE, local)
    data = open(local, "rb").read()
    md5 = hashlib.md5(data).hexdigest()
    if md5 != SOURCE_MD5:
        raise SystemExit("%s has md5 %s, expected %s" % (local, md5, SOURCE_MD5))
    log("Source: %s, a byte copy of fig01_workflow.pdf in the submitted and the revised manuscript "
        "(md5 %s, %d bytes)" % (LOCAL_SRC, md5, len(data)))

    content = stream_object(data, 4)
    P, end_ctm, end_depth = painted_paths(content.decode("latin-1"))
    if not content.startswith(b"1 0 0 -1 0 772.5 cm") or end_ctm != FLIP or end_depth != 0:
        raise SystemExit("unexpected graphics state at the end of the content stream")
    log("Content stream (object 4): %d bytes, %d painted paths; it ends with the q stack empty "
        "and the y-down page matrix" % (len(content), len(P)))
    G = {}
    for name, (i, rgb, sig) in GLYPHS.items():
        p = P[i]
        if p["op"] != "f" or p["fill"] != rgb or ops(p) != sig or p["ctm"] != FLIP:
            raise SystemExit("path #%d (%s) is not the expected glyph" % (i, name))
        G[name] = p
    for a, b in [("c0a", "c0b"), ("c2a", "c2b"), ("c2a", "c2c"), ("c2a", "r2"), ("R2", "R3"), ("R2", "R4")]:
        s, res = scale_fit(G[a], G[b])
        if abs(s - 1) > 1e-3 or res > 0.01:
            raise SystemExit("%s and %s are not the same glyph at the same size" % (a, b))

    exp1 = [p for p in P if p["op"] == "f" and p["fill"] == EXP1_RGB]
    cache = [p for p in P if p["op"] == "f" and p["fill"] == CACHE_RGB]
    ratios = []
    for q in cache:
        for p in exp1:
            m = scale_fit(p, q)
            if m and m[1] < 0.01 and 1.05 < m[0] < 1.15:
                ratios.append(m[0])
    ratio = statistics.median(ratios)
    s = 1.0 / ratio
    for a, b in [("3", "r3"), ("4", "r4")]:
        r, res = scale_fit(G[a], G[b])
        log("   digit %s: CACHE size / EXP 1 size = %.5f (residual %.4f pt)" % (a, r, res))
    log("Size ratio CACHE / EXP 1 text: median %.5f over %d glyph pairs (sd %.5f); scale for the \"0\" s = %.6f"
        % (ratio, len(ratios), statistics.pstdev(ratios), s))

    x = {k: first(v)[0] for k, v in G.items()}
    y = {k: first(v)[1] for k, v in G.items()}
    adv_cache = x["c2c"] - x["c2b"]
    adv = adv_cache * s
    c0_c2 = statistics.mean([x["c0a"] - x["c2a"] - adv_cache, x["c0b"] - x["c2c"] - adv_cache])
    c4_c2 = (x["r4"] - x["R4"]) - (x["r2"] - x["R2"])
    c3_c2 = (x["r3"] - x["R3"]) - (x["r2"] - x["R2"])
    pred34 = adv + s * (c4_c2 - c3_c2)
    log("Digit advance: %.3f pt at CACHE size (\"22\"), %.4f pt at EXP 1 size" % (adv_cache, adv))
    log("Check on the \"34\" of \"534\": first-point distance %.4f pt observed, %.4f pt predicted from the "
        "CACHE-size glyphs" % (x["4"] - x["3"], pred34))

    dx4 = -adv
    x0_a = x["4"] + s * (c0_c2 - c4_c2)
    x0_b = x["3"] + adv + s * (c0_c2 - c3_c2)
    dy02 = statistics.mean([y["c0a"] - y["c2a"], y["c0b"] - y["c2c"]])
    y0_a = y["4"] + s * (dy02 - (y["r4"] - y["r2"]))
    y0_b = y["3"] + s * (dy02 - (y["r3"] - y["r2"]))
    x0, y0 = (x0_a + x0_b) / 2, (y0_a + y0_b) / 2
    log("New \"0\" first point: x %.4f / %.4f, y %.4f / %.4f (from the \"4\" / from the \"3\"); used (%.4f, %.4f)"
        % (x0_a, x0_b, y0_a, y0_b, x0, y0))
    src0 = G["c0b"]
    sx, sy = first(src0)
    tx0, ty0 = x0 - s * sx, y0 - s * sy

    b5, b3, b4, bs = G["5"]["bbox"], G["3"]["bbox"], G["4"]["bbox"], G["s"]["bbox"]
    new4 = transformed_bbox(G["4"], 1.0, dx4, 0.0)
    new0 = transformed_bbox(src0, s, tx0, ty0)
    cover = ((b5[2] + b3[0]) / 2, min(b3[1], b4[1]) - 0.6, b4[2] + 0.6, max(b3[3], b4[3]) + 0.6)
    for nm, bb in [("new 4", new4), ("new 0", new0), ("old 3", b3), ("old 4", b4)]:
        if not (cover[0] <= bb[0] and bb[2] <= cover[2] and cover[1] <= bb[1] and bb[3] <= cover[3]):
            raise SystemExit("%s %s is not inside the cover %s" % (nm, bb, cover))
    if not (b5[2] < cover[0] and cover[2] < bs[0]):
        raise SystemExit("cover reaches the 5 or the s")
    hits = [i for i, p in enumerate(P) if p["bbox"] and overlaps(p["bbox"], cover)]
    if sorted(hits) != sorted([PANEL, CARD, GLYPHS["3"][0], GLYPHS["4"][0]]):
        raise SystemExit("unexpected paths under the cover: %s" % hits)
    card = P[CARD]
    if card["fill"] != "1 1 1" or not (card["bbox"][0] + 10 < cover[0] and cover[2] < card["bbox"][2] - 10
                                        and card["bbox"][1] + 10 < cover[1] and cover[3] < card["bbox"][3] - 10):
        raise SystemExit("the cover is not on the flat white part of the card")
    log("Cover (pt, y from top): x %.3f-%.3f, y %.3f-%.3f; under it only the EXP 1 panel, its white card "
        "(fill 1 1 1, opaque) and the old \"3\" and \"4\"" % (cover[0], cover[2], cover[1], cover[3]))
    log("Gaps: \"5\" to old \"3\" %.3f pt, to new \"4\" %.3f pt; new \"0\" right edge %.3f, \"s\" left edge %.3f"
        % (b3[0] - b5[2], new4[0] - b5[2], new0[2], bs[0]))

    patch_ops = "\n".join([
        "q",
        "1 1 1 rg",
        "%.3f %.3f %.3f %.3f re f" % (cover[0], cover[1], cover[2] - cover[0], cover[3] - cover[1]),
        "%s rg" % EXP1_RGB,
        "q 1 0 0 1 %.4f 0 cm" % dx4,
        path_text(G["4"]) + " f",
        "Q",
        "q %.6f 0 0 %.6f %.4f %.4f cm" % (s, s, tx0, ty0),
        path_text(src0) + " f",
        "Q",
        "Q",
        "",
    ]).encode("ascii")
    new_content = content + patch_ops
    m = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data)
    prev = int(m.group(1))
    xref_dict = data[prev:data.find(b"stream", prev)]
    root = re.search(rb"/Root\s+(\d+ \d+ R)", xref_dict).group(1)
    info = re.search(rb"/Info\s+(\d+ \d+ R)", xref_dict).group(1)
    size = int(re.search(rb"/Size\s+(\d+)", xref_dict).group(1))
    if not xref_dict.startswith(b"%d 0 obj" % (size - 1)) or b"/Type /XRef" not in xref_dict:
        raise SystemExit("unexpected cross-reference section")
    body = zlib.compress(new_content, 9)
    off4 = len(data)
    obj4 = (b"4 0 obj\n<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(body)) + body + b"\nendstream\nendobj\n"
    xnum = size
    offx = off4 + len(obj4)
    rows = b"".join(b"\x01" + o.to_bytes(3, "big") + b"\x00\x00" for o in (off4, offx))
    xbody = zlib.compress(rows, 9)
    xobj = (b"%d 0 obj\n<< /Type /XRef /Size %d /Index [4 1 %d 1] /W [1 3 2] /Root %s /Info %s /Prev %d "
            b"/Length %d /Filter /FlateDecode >>\nstream\n" % (xnum, xnum + 1, xnum, root, info, prev, len(xbody))
            ) + xbody + b"\nendstream\nendobj\n"
    new = data + obj4 + xobj + b"startxref\n%d\n%%%%EOF\n" % offx
    out_path = os.path.join(HERE, OUT)
    with open(out_path, "wb") as f:
        f.write(new)
    log("Wrote %s: %d bytes = the %d submitted bytes + an update of %d bytes (object 4 with %d bytes of patch "
        "operators appended to its content, and cross-reference stream %d with /Prev %d)"
        % (OUT, len(new), len(data), len(new) - len(data), len(patch_ops), xnum, prev))

    new_read = open(out_path, "rb").read()
    if not new_read.startswith(data):
        raise SystemExit("the submitted bytes are not a prefix of the new file")
    if stream_object(new_read[off4 - 1:], 4) != new_content:
        raise SystemExit("object 4 of the update does not decompress to the new content")
    rc, out, err = run(["pdfinfo", out_path])
    pages = re.search(r"Pages:\s*(\d+)", out).group(1)
    psize = re.search(r"Page size:\s*(.*)", out).group(1).strip()
    rc2, out2, err2 = run(["pdffonts", out_path])
    log("pdfinfo: %s page, %s, warnings: %s; pdffonts: %d fonts, warnings: %s" % (
        pages, psize, err.strip() or "none", max(0, len(out2.strip().splitlines()) - 2), err2.strip() or "none"))
    if rc or rc2 or err.strip() or err2.strip() or pages != "1" or not psize.startswith("1350 x 772.5"):
        raise SystemExit("pdfinfo/pdffonts check failed")

    renders = {}
    for tag, pdf in [("before", local), ("after", out_path)]:
        prefix = os.path.join(work, tag)
        rc, _, err = run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", pdf, prefix])
        if rc or err.strip():
            raise SystemExit("pdftoppm on %s: %s" % (tag, err))
        renders[tag] = np.asarray(Image.open(prefix + ".png").convert("RGB"))
    a, b = renders["before"], renders["after"]
    if a.shape != b.shape:
        raise SystemExit("render sizes differ: %s vs %s" % (a.shape, b.shape))
    diff = np.any(a != b, axis=2)
    ys, xs = np.nonzero(diff)
    cpx = [cover[0] * PX, cover[1] * PX, cover[2] * PX, cover[3] * PX]
    inside = (xs >= cpx[0] - 1) & (xs <= cpx[2] + 1) & (ys >= cpx[1] - 1) & (ys <= cpx[3] + 1)
    log("600 dpi renders (pdftoppm, no warnings), %d x %d px: %d pixels differ, %d of them outside the patch box"
        % (a.shape[1], a.shape[0], len(xs), int((~inside).sum())))
    if len(xs):
        log("   changed pixels span x %d-%d, y %d-%d; patch box x %.0f-%.0f, y %.0f-%.0f"
            % (xs.min(), xs.max(), ys.min(), ys.max(), cpx[0], cpx[2], cpx[1], cpx[3]))
    if not len(xs) or not inside.all():
        raise SystemExit("pixel check failed")

    def boxes(img):
        x0p, y0p, x1p, y1p = 7700, 1880, 8160, 1995
        lab, n = ndimage.label(img[y0p:y1p, x0p:x1p].mean(axis=2) < 200)
        return sorted((sl[1].start + x0p, sl[0].start + y0p, sl[1].stop + x0p, sl[0].stop + y0p)
                      for sl in ndimage.find_objects(lab))
    for tag in ("before", "after"):
        bx = boxes(renders[tag])[2:6]
        log("   %-6s digits and \"s\", px x0-x1 / y0-y1: %s" % (tag, "  ".join(
            "%d-%d/%d-%d" % (q[0], q[2], q[1], q[3]) for q in bx)))

    tdir = os.path.join(work, "latex_test")
    os.makedirs(tdir, exist_ok=True)
    shutil.copyfile(local, os.path.join(tdir, "submitted.pdf"))
    shutil.copyfile(out_path, os.path.join(tdir, "patched.pdf"))
    width_bp = 300.0
    with open(os.path.join(tdir, "inclusion_test.tex"), "w", encoding="ascii", newline="\n") as f:
        f.write("\\documentclass{article}\n\\usepackage{graphicx}\n\\pagestyle{empty}\n\\begin{document}\n"
                "\\noindent\\includegraphics[width=%gbp]{submitted.pdf}\n\\newpage\n"
                "\\noindent\\includegraphics[width=%gbp]{patched.pdf}\n\\end{document}\n" % (width_bp, width_bp))
    rc, out, err = run(["pdflatex", "--disable-installer", "-interaction=nonstopmode", "-halt-on-error",
                        "inclusion_test.tex"], cwd=tdir)
    tlog = open(os.path.join(tdir, "inclusion_test.log"), encoding="latin-1").read()
    warn = [l for l in tlog.splitlines() if re.search(r"warning|error", l, re.I)]
    if rc or warn:
        raise SystemExit("pdflatex inclusion test: rc %d, %s" % (rc, warn[:5]))
    rc, _, err = run(["pdftoppm", "-r", str(DPI), "-png", "inclusion_test.pdf", "page"], cwd=tdir)
    pngs = sorted(f for f in os.listdir(tdir) if f.startswith("page") and f.endswith(".png"))
    p1 = np.asarray(Image.open(os.path.join(tdir, pngs[0])).convert("RGB"))
    p2 = np.asarray(Image.open(os.path.join(tdir, pngs[1])).convert("RGB"))
    ty_, tx_ = np.nonzero(np.any(p1 != p2, axis=2))
    k = width_bp / 1350.0 * PX
    exp_w, exp_h = (cover[2] - cover[0]) * k, (cover[3] - cover[1]) * k
    got_w = tx_.max() - tx_.min() + 1 if len(tx_) else 0
    got_h = ty_.max() - ty_.min() + 1 if len(ty_) else 0
    log("pdflatex + graphicx inclusion test (figure at %g bp wide): no warnings; the two pages differ in %d "
        "pixels within a %d x %d px box (patch box at that size: %.1f x %.1f px)"
        % (width_bp, len(tx_), got_w, got_h, exp_w, exp_h))
    if not len(tx_) or got_w > exp_w + 3 or got_h > exp_h + 3:
        raise SystemExit("inclusion test: the change is missing or not local")

    def crop(img, box, zoom):
        im = Image.fromarray(img[box[1]:box[3], box[0]:box[2]])
        return im.resize((im.width * zoom, im.height * zoom), Image.NEAREST) if zoom > 1 else im

    def stack(imgs, gap=12):
        w = max(i.width for i in imgs)
        h = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
        canvas = Image.new("RGB", (w, h), (200, 30, 30))
        yy = 0
        for i in imgs:
            canvas.paste(i, (0, yy))
            yy += i.height + gap
        return canvas
    line = (7000, 1860, 8875, 2010)
    digits = (7690, 1885, 8180, 1995)
    stack([crop(a, line, 1), crop(b, line, 1)]).save(os.path.join(check, "line_before_after_600dpi.png"))
    stack([crop(a, digits, 3), crop(b, digits, 3)]).save(os.path.join(check, "digits_before_after_1800dpi.png"))
    full = Image.fromarray(b)
    full.resize((full.width // 5, full.height // 5), Image.LANCZOS).save(os.path.join(check, "after_page_120dpi.png"))
    log("Crops in check/: line_before_after_600dpi.png and digits_before_after_1800dpi.png (top = submitted, "
        "bottom = patched, red bar between), after_page_120dpi.png (whole patched figure)")
    with open(os.path.join(check, "patch_report.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
