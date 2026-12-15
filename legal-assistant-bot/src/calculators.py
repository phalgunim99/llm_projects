"""Exact answers from the official tables. No AI is involved here."""
import re

from .multilingual_support import BY_STATE, COUNTRIES, NOT_LISTED

VEHICLES = {"car": "car or motorcycle", "heavy": "truck over 3.5 t, or car with trailer",
            "dangerous_goods_or_bus": "bus with passengers, or dangerous goods"}


def penalty(entry: dict) -> str:
    """{"euro": 200, "ban_months": 1, "points": 2} -> "€200, 2 points and a 1-month driving ban" """
    parts = [f"€{entry['euro']:,}"]
    if entry["points"]:
        parts.append(f"{entry['points']} point" + ("s" if entry["points"] > 1 else ""))
    if entry["ban_months"]:
        parts.append(f"a {entry['ban_months']}-month driving ban")
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def speeding_fine(law: dict, over: int, vehicle: str = "car") -> dict:
    if over < 1:
        raise ValueError("The speed must be above the limit")
    row = next(r for r in law["speeding"]
               if r["vehicle"] == vehicle and r["from"] <= over and (r["to"] is None or over <= r["to"]))
    return row


_UNIT = r"\s*(?:km/?h|kmh|kph|kmph|k|stundenkilometer)?"
_OVER = re.compile(rf"(\d{{1,3}}){_UNIT}\s*(?:over|above|too fast|faster than|more than (?:the )?(?:limit|allowed)|zu schnell|zu viel|"
                   rf"drüber|über)", re.I)
_SPEED_IN = re.compile(rf"(\d{{2,3}}){_UNIT}\s*(?:\w+\s+){{0,3}}?(?:in|on|at|where|instead of|statt|bei|im|wo)\s+(?:an?\s+|the\s+|only\s+|"
                       rf"einer?\s+|nur\s+)*(\d{{2,3}}){_UNIT}(?!\s*(?:€|euro|minutes|min|years|jahre|points))", re.I)
_LIMIT_THEN = re.compile(rf"(?:limit|allowed|erlaubt|zone)\D{{0,20}}(\d{{2,3}}){_UNIT}\D{{1,40}}?(?:drove|driving|was|went|doing|gefahren|fuhr)\D{{0,15}}"
                         rf"(\d{{2,3}})", re.I)
_TOPIC = re.compile(r"speed|fast|km/?h|kmh|limit|zone|blitz|schnell|tempo|geschwindigkeit|caught|flashed|radar|"
                    r"drove|driving|gefahren|instead of|statt", re.I)


def read_speeding(question: str) -> dict | None:
    """Find "25 km/h over in town" or "80 in a 50 zone" in a question."""
    if not _TOPIC.search(question):
        return None
    over = speed = limit = None
    if m := _SPEED_IN.search(question):
        speed, limit = int(m[1]), int(m[2])
    elif m := _LIMIT_THEN.search(question):
        limit, speed = int(m[1]), int(m[2])
    elif m := _OVER.search(question):
        over = int(m[1])
    if speed and limit:
        over = speed - limit
    if not over or over < 1 or over > 250:
        return None
    q = question.lower()
    place = None
    if re.search(r"outside|autobahn|motorway|highway|freeway|country road|rural|außerorts|landstra", q):
        place = "out"
    elif re.search(r"in town|inside|city|town|village|built-up|residential|school|innerorts|stadt|ortschaft|dorf", q):
        place = "in"
    vehicle = "car"
    if re.search(r"dangerous goods|gefahrgut|\bbus\b|\bcoach\b", q):
        vehicle = "dangerous_goods_or_bus"
    elif re.search(r"truck|lorry|trailer|caravan|lkw|anhänger|wohnwagen", q):
        vehicle = "heavy"
    return {"over": over, "place": place, "vehicle": vehicle}


def _mentions(question: str, names: list[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", question, re.I) for n in names)


def licence_country(law: dict, question: str) -> dict | None:
    """Which tests does the holder of a licence from this country have to take?"""
    if not re.search(r"licen[cs]e|führerschein|fahrerlaubnis|permit|driv|fahren", question, re.I):
        return None
    states = {r["country"].lstrip("– "): r for r in law["licences"] if r["country"].startswith("–")}
    for name, row in states.items():
        if _mentions(question, [name, name.replace("é", "e"), name.removesuffix(" State")]):
            return {"country": name, "row": row}
    for country, names in BY_STATE.items():
        # "US" only in capitals, because "us" is also a normal word.
        if _mentions(question, names) or (country == "the USA" and re.search(r"\bU\.?S\.?(?!\w)", question)):
            return {"country": country, "row": None, "by_state": True}
    for row in law["licences"]:
        key = "Taiwan" if "Taiwan" in row["country"] else row["country"]
        if not row["country"].startswith("–") and _mentions(question, [key, *COUNTRIES.get(key, [])]):
            names = COUNTRIES.get(key)
            return {"country": names[0].upper() if names and len(names[0]) < 3 else (names[0].title() if names else key), "row": row}
    for country, names in NOT_LISTED.items():
        if _mentions(question, names):
            return {"country": country, "row": None, "by_state": False}
    return None
