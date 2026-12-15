"""Download German traffic law and turn it into data: python -m src.data_preprocessing [--latest]

The texts come from gesetze-im-internet.de, the official website for German federal law, through a
daily public archive on GitHub (QuantLaw/gesetze-im-internet). Without --latest a fixed version is
used, so that results can be repeated. German laws are not protected by copyright (UrhG, section 5).

Result: data/law.json with
  sections   one entry per paragraph of each law
  fines      every offence in the fine catalogue, with fine, driving ban and points
  speeding   the speeding tables
  licences   countries whose driving licences can be exchanged without (some) tests
"""
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from . import config

REPO = "https://github.com/QuantLaw/gesetze-im-internet.git"
VERSION = "b51f954621a961bf8bd2cf540402c17432f9ce34"  # 13 December 2026
LAWS = {  # short name: (folder and file in the archive, address on gesetze-im-internet.de)
    "StVO": ("stvo_2013/BJNR036710013", "stvo_2013"),    # traffic rules
    "BKatV": ("bkatv_2013/BJNR049800013", "bkatv_2013"),  # fines
    "StVG": ("stvg/BJNR004370909", "stvg"),              # road traffic act: alcohol, points, probation
    "FeV": ("fev_2010/BJNR198000010", "fev_2010"),       # driving licences
    "eKFV": ("ekfv/BJNR075610019", "ekfv"),              # e-scooters
}
# StVG and FeV also contain rules for authorities and registers. Only these parts matter to road users.
KEEP = {
    "StVG": {"2a", "2d", "3", "4", "4a", "7", "18", "21", "22", "23", "24", "24a", "24c", "25", "25a"},
    "FeV": {"1", "2", "3", "4", "5", "6", "7", "10", "15", "16", "17", "19", "20", "22a", "23", "24a", "25a", "25b",
            "28", "29", "30", "31", "40", "42", "46", "47", "48a"},
}


def download(version: str, dest: Path) -> dict[str, Path]:
    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", str(dest), *args], check=True, capture_output=True).stdout

    git("init", "-q")
    git("remote", "add", "origin", REPO)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", version)
    paths = {}
    for law, (file, _) in LAWS.items():
        paths[law] = dest / f"{law}.xml"
        paths[law].write_bytes(git("show", f"FETCH_HEAD:data/items/{file}.xml"))
    return paths


def text_of(element, skip_tables: bool = True) -> str:
    """Plain text without footnotes and editorial notes."""
    out = []

    def walk(node):
        if node.tag in {"FnR", "kommentar", "noindex", "Split"} or (skip_tables and node.tag == "table"):
            out.append(node.tail or "")
            return
        out.append(" " if node.tag == "BR" else "")
        out.append(node.text or "")
        for child in node:
            walk(child)
        if node.tag in {"P", "DD", "DT", "LA", "entry", "Title"}:
            out.append(" ")
        out.append(node.tail or "")

    walk(element)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def norms(path: Path) -> list[tuple[str, str, ET.Element]]:
    """(name, title, element) of every section and annex."""
    return [(n.findtext("metadaten/enbez") or "",
             text_of(n.find("metadaten/titel")) if n.find("metadaten/titel") is not None else "", n)
            for n in ET.parse(path).getroot().findall("norm")]


def rows(element) -> list[list[str]]:
    return [[text_of(e) for e in row.findall("entry")] for row in element.iter("row")]


def read_sections(law: str, path: Path) -> list[dict]:
    sections = []
    for name, title, norm in norms(path):
        match = re.fullmatch(r"§ (\d+[a-z]?)", name)
        if not match or (law in KEEP and match[1] not in KEEP[law]) or law == "BKatV":
            continue
        for p in norm.findall("textdaten/text/Content/P"):
            text = text_of(p)
            if len(text) < 20 or text.startswith("(+++") or "(weggefallen)" in text[:20]:
                continue
            number = re.match(r"\((\d+[a-z]?)\)", text)
            sections.append({
                "id": f"{law} § {match[1]}" + (f" ({number[1]})" if number else ""),
                "law": law, "title": title, "text": text,
                "url": f"https://www.gesetze-im-internet.de/{LAWS[law][1]}/__{match[1]}.html",
            })
    return sections


def read_points(fev: Path) -> dict[str, dict[str, int]]:
    """FeV annex 13 says how many points each offence costs.
    Returns {catalogue number: {"in": points in town, "out": points outside}}."""
    annex = next(n for name, _, n in norms(fev) if name == "Anlage 13")
    points: dict[str, dict[str, int]] = {}
    number = r"\d+[a-z]?(?:\.\d+)*[a-z]?"
    for cells in rows(annex):
        if len(cells) != 3 or not re.match(r"[23]\.\d", cells[0]) or cells[0].startswith(("2.1", "3.6")):
            continue
        value, listed = (2 if cells[0][0] == "2" else 1), cells[2]
        only = {}
        for note in re.findall(r"\(([^)]*nur[^)]*)\)", listed):  # "(11.3.6 nur innerhalb geschlossener Ortschaften)"
            where = "in"
            for part in reversed(re.findall(rf"({number}) nur (innerhalb|außerhalb)", note)):
                where = "in" if part[1] == "innerhalb" else "out"
                only[part[0]] = where
        listed = re.sub(r"\([^)]*\)", "", listed)
        numbers = set(re.findall(number, re.sub(r"Tabelle \d", "", listed)))
        for first, last in re.findall(rf"({number}) bis ({number})", listed):
            stem, a = first.rsplit(".", 1) if "." in first else ("", first)
            if a.isdigit() and last.rsplit(".", 1)[-1].isdigit() and last.startswith(stem):
                numbers |= {f"{stem}.{i}" for i in range(int(a), int(last.rsplit(".", 1)[-1]) + 1)}
        for n in numbers:
            for where in ([only[n]] if n in only else ["in", "out"]):
                entry = points.setdefault(n, {"in": 0, "out": 0})
                entry[where] = max(entry[where], value)
    return points


def money(text: str) -> int | None:
    match = re.match(r"\s*(\d[\d   ]*)(?:€|$)", text)
    return int(re.sub(r"\D", "", match[1])) if match else None


def ban(text: str) -> int:
    match = re.search(r"(\d+) Monat", text)
    return int(match[1]) if match else 0


def read_fines(bkatv: Path, points: dict) -> dict[str, dict]:
    annexes = {title: n for name, title, n in norms(bkatv) if name in {"Anlage", "Anhang"}}
    catalogue = next(n for t, n in annexes.items() if "Bußgeldkatalog" in t)
    own, above, fines = {}, {}, {}
    for row in catalogue.iter("row"):
        cells = cells_by_column(row)
        number = cells.get("col1", "")
        if not re.fullmatch(r"\d+[a-z]?(?:\.\d+[a-z]?)*", number):
            continue
        text = " ".join(filter(None, (cells.get("col2"), cells.get("col3"))))
        parents = [".".join(number.split(".")[:i]) for i in range(1, number.count(".") + 1)]
        parent = parents[-1] if parents else ""
        if text.startswith("–"):  # "– with danger" adds to the entry above it
            text = ": ".join(filter(None, (above.get(parent), text.lstrip("– "))))
        else:
            above[parent] = text
        own[number] = text
        amount = cells.get("col5", "")
        fines[number] = {
            "number": number, "text": ": ".join(own[p] for p in [*parents, number] if own.get(p)),
            "euro": money(amount), "ban_months": ban(amount), "points": max(points.get(number, {"in": 0}).values()),
        }
    distance = next(n for t, n in annexes.items() if "Nummer 12 " in t)
    speed, unit = "", "einem vorausfahrenden Fahrzeug nicht genug Abstand gehalten"
    for cells in rows(distance):
        if re.fullmatch(r"12\.[567]", cells[0]):
            speed = cells[2]
        elif re.fullmatch(r"12\.[567]\.\d", cells[0]):
            detail = cells[2].rstrip(". ")
            fines[cells[0]] = {"number": cells[0], "text": f"{unit}: {speed}: {detail}", "euro": money(cells[3]),
                               "ban_months": ban(cells[4]), "points": max(points.get(cells[0], {"in": 0}).values())}
    return {k: v for k, v in fines.items() if v["euro"]}


def read_speeding(bkatv: Path, points: dict) -> list[dict]:
    table = next(n for name, title, n in norms(bkatv) if name == "Anhang" and "Nummer 11 " in title)
    vehicles = {"11.1": "heavy", "11.2": "dangerous_goods_or_bus", "11.3": "car"}
    entries = []
    for cells in rows(table):
        if not re.fullmatch(r"11\.\d\.\d+", cells[0]) or "Minuten" in cells[1]:
            continue  # the "for more than 5 minutes" rows are a special case for trucks
        low, high = {
            "bis": lambda n: (1, n[0]), "über": lambda n: (n[0] + 1, None),
        }.get(cells[1].split()[0], lambda n: (n[0], n[1]))([int(n) for n in re.findall(r"\d+", cells[1])])
        p = points.get(cells[0], {"in": 0, "out": 0})
        bans = cells[4:] if len(cells) > 4 else ["", ""]
        entries.append({"number": cells[0], "vehicle": vehicles[cells[0].rsplit(".", 1)[0]], "from": low, "to": high,
                        "in": {"euro": money(cells[2]), "ban_months": ban(bans[0]), "points": p["in"]},
                        "out": {"euro": money(cells[3]), "ban_months": ban(bans[1]), "points": p["out"]}})
    return entries


def read_licences(fev: Path) -> list[dict]:
    annex = next(n for name, _, n in norms(fev) if name == "Anlage 11")
    return [{"country": re.sub(r"\s*\d+\)$", "", c[0]), "classes": c[1], "theory_test": c[2], "driving_test": c[3]}
            for c in rows(annex) if len(c) == 4 and c[0] and "Ausstellungsstaat" not in c[0] and c[2]]


def cells_by_column(row) -> dict[str, str]:
    """Some rows name their columns and some don't. Unnamed cells simply go into the next column."""
    cells, position = {}, 1
    for entry in row.findall("entry"):
        name = entry.get("colname") or entry.get("namest")
        position = int(name.removeprefix("col")) if name else position
        cells[f"col{position}"] = text_of(entry)
        position = int((entry.get("nameend") or f"col{position}").removeprefix("col")) + 1
    return cells


def status(path: Path) -> str:
    notes = [s.findtext("standkommentar") for s in ET.parse(path).getroot().iter("standangabe")
             if s.findtext("standtyp") == "Stand"]
    return re.sub(r"\s+", " ", notes[0]).strip() if notes else ""


def build(paths: dict[str, Path], version: str) -> dict:
    points = read_points(paths["FeV"])
    return {
        "version": version, "status": {law: status(p) for law, p in paths.items()},
        "sections": [s for law, p in paths.items() for s in read_sections(law, p)],
        "fines": read_fines(paths["BKatV"], points), "speeding": read_speeding(paths["BKatV"], points),
        "licences": read_licences(paths["FeV"]),
    }


def main(latest: bool = False) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        version = "data" if latest else VERSION  # "data" is the branch with the newest texts
        law = build(download(version, Path(tmp)), "latest" if latest else "2026-12-13")
    config.DATA.mkdir(exist_ok=True)
    config.LAW_JSON.write_text(json.dumps(law, ensure_ascii=False, indent=1))
    print(", ".join(f"{len(law[k])} {k}" for k in ("sections", "fines", "speeding", "licences")))


def load() -> dict:
    if not config.LAW_JSON.exists():
        raise FileNotFoundError("There is no data yet. Run: python -m src.data_preprocessing")
    return json.loads(config.LAW_JSON.read_text())


if __name__ == "__main__":
    main("--latest" in sys.argv[1:])
