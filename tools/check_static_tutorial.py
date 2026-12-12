"""Check the static Field tutorial pages, local assets and Python examples."""

import ast
import json
import posixpath
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "id" and value:
                self.ids.add(value)
            if name in {"href", "src", "poster"} and value:
                self.links.append(value)


def check(root):
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if "index.html" not in files:
        raise ValueError("Missing tutorial index.html")

    pages = {}
    links = {}
    examples = 0
    for name in sorted(files):
        path = root / name
        if path.suffix == ".html":
            page = Page()
            page.feed(path.read_text(encoding="utf-8"))
            page.close()
            pages[name] = page
            links[name] = page.links
        elif path.suffix == ".css":
            css = path.read_text(encoding="utf-8")
            links[name] = re.findall(r"""url\(\s*['"]?([^\s)'"]+)""", css)
        elif path.suffix == ".md":
            source = path.read_text(encoding="utf-8")
            for code in re.findall(r"^```python\n(.*?)^```", source, re.M | re.S):
                ast.parse(code, filename=name)
                examples += 1
            prose = re.sub(r"^```.*?^```", "", source, flags=re.M | re.S)
            links[name] = re.findall(r"\[[^\]]*\]\(([^)]+)\)", prose)
        elif path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))

    checked = 0
    for name, targets in links.items():
        for target in targets:
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            dest = name
            if url.path:
                dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(url.path)))
            if dest not in files:
                raise ValueError(f"{name}: missing local file {target}")
            if dest in pages and url.fragment and unquote(url.fragment) not in pages[dest].ids:
                raise ValueError(f"{name}: missing anchor {target}")
            checked += 1
    print(f"Checked {len(pages)} pages, {checked} local references and {examples} Python examples.")


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1] / "docs" / "Tutorial")
