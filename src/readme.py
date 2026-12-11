"""Write the latest results into README.md between the RESULTS markers."""
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def put_results(markdown: str, readme: Path = Path("README.md")) -> None:
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{markdown.strip()}\n{END}{tail}", encoding="utf-8")
