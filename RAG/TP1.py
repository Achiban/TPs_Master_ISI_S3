import re
import string
import unicodedata

texte_bruite = """<p>VOICI !!! un autre TEXTE à purifier... 456 $ <span>
Avec des lettres accentuées, des espaces irréguliers, et des caractères invisibles \u200c\u200b . ???</span></p>"""

texte = re.sub(r"<.*?>", "", texte_bruite)
texte = re.sub(r"[\u200b\u200c\u200d]", "", texte)
texte = texte.lower().strip()
texte = texte.translate(str.maketrans("", "", string.punctuation))

# Suppression des accents
texte = unicodedata.normalize("NFD", texte)
texte = "".join(
    c for c in texte
    if not unicodedata.combining(c)
)

texte = re.sub(r"\d+", "", texte)
texte = re.sub(r"euro|\$", " euro ", texte)
texte = re.sub(r"\s+", " ", texte).strip()

print(texte)