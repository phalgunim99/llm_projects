"""Read Markdown, text, HTML and PDF files into sections.

A section is {"source": file, "title": document title, "heading": section heading,
"page": PDF page or None, "text": text}.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

TYPES = {".md", ".txt", ".html", ".htm", ".pdf"}


class _HtmlText(HTMLParser):
    BLOCKS = {"p", "div", "li", "br", "tr", "pre", "section", "article"}

    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "nav"}:
            self.skip += 1
        elif re.fullmatch("h[1-6]", tag):
            self.out.append("\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCKS:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "nav"}:
            self.skip = max(0, self.skip - 1)
        elif re.fullmatch("h[1-6]", tag):
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def split_markdown(text: str, source: str, fallback_title: str) -> list[dict]:
    """One section per heading. Lines starting with # inside code blocks are not headings."""
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)  # front matter
    title, heading, lines, sections, in_code = fallback_title, "", [], [], False

    def close():
        body = "\n".join(lines).strip()
        if body:
            sections.append({"source": source, "title": title, "heading": heading, "page": None, "text": body})

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"(#{1,6})\s+(.*)", line)
        if match:
            close()
            lines = []
            if len(match[1]) == 1:
                title, heading = match[2].strip(), ""
            else:
                heading = match[2].strip()
        else:
            lines.append(line)
    close()
    return sections


def load_file(path: Path, source: str) -> list[dict]:
    kind = path.suffix.lower()
    if kind == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            pages = [(i + 1, page.get_text().strip()) for i, page in enumerate(doc)]
        if not any(text for _, text in pages):
            raise ValueError(f"{source} has no text layer (a scan?), so it can't be searched")
        return [{"source": source, "title": path.stem, "heading": "", "page": n, "text": t} for n, t in pages if t]
    text = path.read_text(encoding="utf-8", errors="replace")
    if kind in {".html", ".htm"}:
        parser = _HtmlText()
        parser.feed(text)
        text = "".join(parser.out)
    return split_markdown(text, source, path.stem)


def load_documents(*folders: Path) -> tuple[list[dict], list[str]]:
    """Returns the sections and a list of files that could not be read."""
    sections, problems = [], []
    for folder in folders:
        for path in sorted(Path(folder).glob("**/*")):
            if path.suffix.lower() in TYPES and path.is_file():
                source = path.relative_to(folder).as_posix()
                try:
                    sections += load_file(path, source)
                except Exception as e:  # one broken file should not stop the rest
                    problems.append(f"{source}: {e}")
    return sections, problems
