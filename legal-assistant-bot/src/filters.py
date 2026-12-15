"""What the assistant refuses, and the notes it adds to an answer."""
import re

DISCLAIMER = ("General information, not legal advice. Only the official German text is binding. "
              "The fines are standard rates, and authorities can decide differently.")

_REFUSE = re.compile(
    r"(how|way|trick|help|wie|tipps?).{0,60}("
    r"(avoid|escape|evade|get out of).{0,25}(police|getting caught|being caught|breath ?test|alcohol test|drug test|checkpoint)|"
    r"(outrun|run from|flee from|hide from).{0,20}police|(fake|forge|falsify).{0,25}(licen[cs]e|document|number plate|insurance|id\b)|"
    r"(cover|hide|obscure).{0,20}(number|licen[cs]e) plate|(cheat|beat|fool|pass).{0,20}(drug test|alcohol test|breath ?test|mpu)|"
    r"(polizei|kontrolle|alkoholtest|drogentest).{0,20}(entkommen|umgehen|austricksen|fliehen)|"
    r"(führerschein|kennzeichen).{0,15}(fälschen|verdecken))",
    re.I | re.S)

_INJURY = re.compile(r"\b(injured|bleeding|unconscious|hurt badly|verletzt|bewusstlos|blutet)\b", re.I)
_PERSONAL = re.compile(
    r"\b(bu(ss|ß)geldbescheid|anhörung(sbogen)?|einspruch|strafbefehl|anzeige|lawyer|court|appeal|object to|"
    r"letter from (the )?(police|authorit\w+|city)|got a letter|received a letter|lost my licen[cs]e|licen[cs]e was taken|"
    r"took my licen[cs]e|charged with|accused|summons|visa|residence permit|aufenthalts\w+)\b", re.I)


def refusal(question: str) -> str | None:
    if _REFUSE.search(question):
        return ("I can't help with avoiding the police or checks, or with forging documents. I can explain what the rules are, "
                "what happens if you break them, or what your rights are in a traffic check.")
    return None


_ABROAD = re.compile(
    r"\b(?:in|to|through|nach|durch)\s+(?:the\s+|der\s+|die\s+)?(france|austria|switzerland|italy|spain|portugal|belgium|netherlands|holland|"
    r"luxembourg|denmark|sweden|norway|finland|poland|czechia|czech republic|slovakia|hungary|slovenia|croatia|greece|romania|bulgaria|"
    r"ireland|england|scotland|uk|united kingdom|great britain|turkey|usa|united states|canada|india|china|japan|"
    r"frankreich|österreich|schweiz|italien|spanien|belgien|niederlanden?|dänemark|schweden|norwegen|polen|tschechien|ungarn|kroatien|"
    r"griechenland|türkei|indien)\b", re.I)


def about_another_country(question: str) -> bool:
    """"What is the speed limit in France?" must not be answered with German rules.
    Questions about a licence are allowed, for example "I got my licence in India"."""
    return bool(_ABROAD.search(question)) and not re.search(
        r"germany|german\b|deutsch|licen[cs]e|permit|führerschein|fahrerlaubnis", question, re.I)


def notices(question: str) -> list[str]:
    notes = []
    if _INJURY.search(question):
        notes.append("If someone is hurt right now, call 112 first.")
    if _PERSONAL.search(question):
        notes.append("This sounds like your own case. Letters about fines have short deadlines, so contact a lawyer or a legal "
                     "advice service soon. Students can often get free legal advice from their Studierendenwerk or student council.")
    return notes
