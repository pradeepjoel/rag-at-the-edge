import re
from html.parser import HTMLParser


def clean_text(text):
    return " ".join(text.replace("\x00", " ").split())


class _DefinitionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "li", "div", "tr"}:
            self.parts.append(" ")
        elif tag == "sup":
            self.parts.append("^")

    def handle_endtag(self, tag):
        if tag in {"p", "li", "div", "tr"}:
            self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def definition_text(value):
    parser = _DefinitionParser()
    parser.feed(value)
    parser.close()
    # The source contains UTF-8 punctuation decoded a second time as Latin-1.
    text = "".join(parser.parts)
    return clean_text(re.sub(r"Â(?=[¼½¾°±])", "", text))
