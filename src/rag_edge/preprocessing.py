import re

def clean_text(text):
    return re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()
