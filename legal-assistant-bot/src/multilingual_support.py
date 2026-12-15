"""Language detection and the words that the calculators need in English and German.

Search itself works in about 100 languages, because the search model is multilingual. Answers are in
English, with the official German text next to them.
"""
import re

_GERMAN = set("der die das und ist ich nicht ein eine einen mit auf für wie was darf muss kann wenn zu im in den dem "
              "bei ohne man mein wird werden oder auch von bin habe kostet strafe schnell gefahren fahren".split())
_ENGLISH = set("the a an is are i my not with on for how what can may must if to in at without you do does did was "
               "or of have has will be much drive driving fine speed when where it".split())


def detect_language(text: str) -> str:
    """"en", "de" or "other"."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return "other"
    german = sum(w in _GERMAN for w in words) + (2 if re.search("[äöüß]", text.lower()) else 0)
    english = sum(w in _ENGLISH for w in words)
    if max(german, english) == 0 or max(german, english) < len(words) / 6:
        return "other"
    return "de" if german > english else "en"


# English and other common names for the German country names in FeV annex 11
COUNTRIES = {
    "Albanien": ["albania", "albanian"], "Andorra": ["andorra"], "Bosnien und Herzegowina": ["bosnia", "bosnian"],
    "Französisch-Polynesien": ["french polynesia"], "Gibraltar": ["gibraltar"], "Guernsey": ["guernsey"],
    "Insel Man": ["isle of man"], "Israel": ["israel", "israeli"], "Japan": ["japan", "japanese"], "Jersey": ["jersey"],
    "Kosovo": ["kosovo"], "Moldau": ["moldova", "moldovan"], "Republik Nordmazedonien": ["north macedonia", "macedonian"],
    "Monaco": ["monaco"], "Montenegro": ["montenegro"], "Namibia": ["namibia", "namibian"],
    "Neukaledonien": ["new caledonia"], "Neuseeland": ["new zealand"],
    "Republik Korea": ["south korea", "korea", "korean", "südkorea"], "San Marino": ["san marino"],
    "Schweiz": ["switzerland", "swiss"], "Serbien": ["serbia", "serbian"], "Singapur": ["singapore"],
    "Südafrika": ["south africa", "south african"], "Taiwan": ["taiwan", "taiwanese"], "Ukraine": ["ukraine", "ukrainian"],
    "Vereinigtes Königreich": ["united kingdom", "uk", "british", "britain", "england", "scotland", "wales", "northern ireland"],
}
# Countries that decide state by state. Their entries in the annex are states, not countries.
BY_STATE = {
    "the USA": ["usa", "united states", "american", "america", "u.s.", "us license", "us licence"],
    "Canada": ["canada", "canadian", "kanada"], "Australia": ["australia", "australian", "australien"],
}
# Frequently asked countries that are not in the annex. Any other country gets the general answer.
NOT_LISTED = {
    "India": ["india", "indian", "indien"], "Pakistan": ["pakistan", "pakistani"], "Bangladesh": ["bangladesh", "bangladeshi"],
    "Nepal": ["nepal", "nepali"], "Sri Lanka": ["sri lanka"], "China": ["china", "chinese"], "Iran": ["iran", "iranian"],
    "Turkey": ["turkey", "turkish", "türkiye", "türkei"], "Egypt": ["egypt", "egyptian", "ägypten"],
    "Syria": ["syria", "syrian", "syrien"], "Nigeria": ["nigeria", "nigerian"], "Brazil": ["brazil", "brazilian", "brasilien"],
    "Mexico": ["mexico", "mexican", "mexiko"], "Russia": ["russia", "russian", "russland"], "Vietnam": ["vietnam", "vietnamese"],
    "Indonesia": ["indonesia", "indonesian", "indonesien"], "Ghana": ["ghana"], "Morocco": ["morocco", "moroccan", "marokko"],
    "Colombia": ["colombia", "colombian", "kolumbien"], "Georgia": ["georgian licence", "georgian license"],
}
