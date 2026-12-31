#!/usr/bin/env python3
"""charts.py - the README's bar charts from docs/readme/results.json, as SVG, in English (and in the language of charts.ru.json, if it is there). No packages needed.
   tools/charts.py            writes docs/readme/{flash,qwen4,reading,progress}.en.svg
"""
import json, os
from xml.sax.saxutils import escape

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../docs/readme")
D = json.load(open(os.path.join(DIR, "results.json"), encoding="utf-8"))
OWN, OTHER, INK, SOFT, GRID, PAPER = "#C8501A", "#8A9793", "#14231F", "#586661", "#D9DFDC", "#FFFFFF"
T = {
 "en": {"code": "Writing new code", "edit": "Editing a file", "four": "Four requests at once", "unit": "tokens per second, more is better",
        "note": "Same card, same requests, timed at the client. Other engines: {0}.", "read": "Reading a long prompt",
        "flash_read": "Qwen3.8-Flash-Next, 62-64 thousand tokens", "qwen4_read": "Qwen4-35B-A3B, 32 thousand tokens",
        "progress": "Qwen3.8-Flash-Next: how the speed grew in three days", "p_code": "code", "p_edit": "edits", "strata": "Strata, code: ",
        "steps": ["first version", "expert swaps", "CPU experts", "new NVFP4 unpacking", "2 GiB cache", "DFlash 2 drafts", "tuned launches"]}}
if os.path.exists(os.path.join(DIR, "charts.ru.json")):
    T["ru"] = json.load(open(os.path.join(DIR, "charts.ru.json"), encoding="utf-8"))


def num(v, lang):
    if v >= 1000:
        return format(round(v), ",").replace(",", "," if lang == "en" else " ")
    return ("%.1f" % v).replace(".", "." if lang == "en" else ",") if v % 1 else "%d" % v


def text(x, y, s, size=14, color=INK, weight=400, anchor="start"):
    return '<text x="%.1f" y="%.1f" font-size="%d" fill="%s" font-weight="%d" text-anchor="%s">%s</text>' % (x, y, size, color, weight, anchor, escape(s))


def bar(x, y, w, h, color):
    r = min(4, w / 2)
    return '<path d="M%.1f %.1fh%.1fa%g %g 0 0 1 %g %gv%.1fa%g %g 0 0 1 %g %gh%.1fz" fill="%s"/>' % (x, y, w - r, r, r, r, r, h - 2 * r, r, r, -r, r, -(w - r), color)


def page(w, h, body, title):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s" font-family="Segoe UI,Helvetica,Arial,sans-serif">'
            '<rect width="%d" height="%d" rx="10" fill="%s"/>%s</svg>\n') % (w, h, w, h, escape(title, {'"': "&quot;"}), w, h, PAPER, "".join(body))


def groups(title, parts, lang, note):
    """parts: (heading, engines, values); every group on the same scale unless the unit differs"""
    top, left, right, y, out = max(v for _, _, vs in parts for v in vs), 118, 800, 66, [text(28, 38, title, 20, INK, 700)]
    out.append(text(28, 60, T[lang]["unit"], 13, SOFT))
    for head, names, values in parts:
        y += 30
        out.append(text(28, y, head, 15, INK, 600))
        y += 10
        for n, v in zip(names, values):
            own = n == "NibblerFork"
            w = (right - left) * v / top
            out += [text(left - 10, y + 15, n, 13, INK if own else SOFT, 600 if own else 400, "end"), bar(left, y, max(w, 3), 20, OWN if own else OTHER),
                    text(left + max(w, 3) + 8, y + 15, num(v, lang), 14, INK, 700 if own else 400)]
            y += 26
    y += 26
    out.append(text(28, y, note, 12, SOFT))
    return page(900, y + 20, out, title)


def progress(lang):
    t, rows = T[lang], D["progress"]
    x0, y0, H, W, top = 60, 350, 250, 800, 250
    out = [text(28, 38, t["progress"], 20, INK, 700), text(28, 60, t["unit"], 13, SOFT)]
    for i, (name, c) in enumerate(((t["p_code"], OWN), (t["p_edit"], "#1F5C50"))):
        out += ['<rect x="%d" y="49" width="12" height="12" rx="2" fill="%s"/>' % (640 + i * 100, c), text(658 + i * 100, 60, name, 13, INK)]
    for v in (0, 50, 100, 150, 200, 250):
        y = y0 - H * v / top
        out += ['<path d="M%d %.1fh%d" stroke="%s"/>' % (x0, y, W, GRID), text(x0 - 8, y + 4, str(v), 12, SOFT, 400, "end")]
    band = W / len(rows)
    for i, (_, code, edit) in enumerate(rows):
        x = x0 + band * i + band / 2
        for dx, v, c in ((-25, code, OWN), (1, edit, "#1F5C50")):
            h = max(H * v / top, 5)
            out.append('<path d="M%.1f %.1fv%.1fa4 4 0 0 1 4 -4h16a4 4 0 0 1 4 4v%.1fz" fill="%s"/>' % (x + dx, y0, -(h - 4), h - 4, c))
            if i in (0, len(rows) - 1):
                out.append(text(x + dx + (22 if dx < 0 else 0), y0 - h - 6, num(v, lang) if v % 1 else num(v + 0.0001, lang), 12, INK, 600, "end" if dx < 0 else "start"))
        words, line = t["steps"][i].split(" "), ""
        lines = []
        for w in words:
            if len(line + " " + w) > 14 and line:
                lines.append(line); line = w
            else:
                line = (line + " " + w).strip()
        for k, l in enumerate(lines + [line]):
            out.append(text(x, y0 + 20 + 15 * k, l, 12, SOFT, 400, "middle"))
    strata = D["flash"]["code"][D["flash"]["engines"].index("Strata")]
    y = y0 - H * strata / top
    out += ['<path d="M%d %.1fh%d" stroke="%s" stroke-width="1.5" stroke-dasharray="6 4"/>' % (x0, y, W, SOFT), '<rect x="%d" y="%.1f" width="130" height="18" fill="%s"/>' % (x0 + 4, y - 21, PAPER), text(x0 + 6, y - 7, t["strata"] + num(strata, lang), 12, SOFT, 600)]
    return page(900, 408, out, t["progress"])


def main():
    for lang in T:
        t = T[lang]
        for m in ("flash", "qwen4"):
            d = D[m]
            s = groups(d["model"], [(t[k], d["engines"], d[k]) for k in ("code", "edit", "four")], lang, t["note"].format(d["others_from"]))
            open(os.path.join(DIR, "%s.%s.svg" % (m, lang)), "w", encoding="utf-8").write(s)
        s = groups(t["read"], [(t[m + "_read"], D[m]["engines"], D[m]["reading"]) for m in ("flash", "qwen4")], lang, t["note"].format(D["reading_from"]))
        open(os.path.join(DIR, "reading.%s.svg" % lang), "w", encoding="utf-8").write(s)
        open(os.path.join(DIR, "progress.%s.svg" % lang), "w", encoding="utf-8").write(progress(lang))
    print("written: " + os.path.normpath(DIR))


if __name__ == "__main__":
    main()
