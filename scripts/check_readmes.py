"""Check bilingual README navigation, structure, and runnable examples."""
import argparse
import ast
import os
from functools import lru_cache
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GUIDES = {
    page.relative_to(folder)
    for folder in (ROOT / "docs/en", ROOT / "docs/zh")
    for page in folder.rglob("*.md")
}
PAIRS = [
    (Path("README.md"), Path("README_zh.md")),
    (Path("docs/README.md"), Path("docs/README_zh.md")),
] + [
    (Path("docs/en") / name, Path("docs/zh") / name) for name in sorted(GUIDES)
]


def examples(text):
    for language, block in re.findall(r"^```(\w+)\n(.*?)^```", text, re.M | re.S):
        if language in {"bash", "python", "bibtex"}:
            yield language, [line.rstrip() for line in block.splitlines()
                             if line.strip() and not line.lstrip().startswith("#")]


def prose(text):
    return re.sub(r"```.*?```", "", text, flags=re.S)


def inline_commands(text):
    return set(re.findall(r"`((?:--|python |torchrun )[^`\n]*)`", prose(text)))


@lru_cache(maxsize=None)
def anchors(path):
    """Collect the explicit anchors and Markdown heading slugs used in the guides."""
    text = prose(path.read_text(encoding="utf-8"))
    result = set(re.findall(r'<a (?:id|name)="([^"]+)"', text))
    for heading in re.findall(r"^#+ (.+)$", text, re.M):
        slug = re.sub(r"[^\w -]", "", heading.lower()).strip().replace(" ", "-")
        result.add(slug)
    return result


def check_examples(path, text):
    for language, code in re.findall(r"^```(python|bash)\n(.*?)^```", text, re.M | re.S):
        if language == "python":
            try:
                ast.parse(code)
            except SyntaxError as exc:
                yield f"{path} has invalid Python syntax at {exc.text!r}"
        else:
            result = subprocess.run(["bash", "-n"], input=code, capture_output=True, text=True)
            if result.returncode:
                yield f"{path} has invalid shell syntax: {result.stderr.strip()}"
        for example in re.findall(r"(?:[\w-]+/)*examples/[\w./-]+", code):
            if not (ROOT / example).exists():
                yield f"{path} refers to missing example {example}"


def check_page(path, text):
    for link in re.findall(r'(?:\]\(|(?:href|src)=")([^)"\s]+)', prose(text)):
        if "://" in link:
            continue
        target, _, fragment = link.partition("#")
        local = ROOT / (path.parent / target if target else path)
        if not local.exists():
            yield f"{path} has a broken local link to {target}"
        elif fragment and local.suffix == ".md" and fragment not in anchors(local):
            yield f"{path} has a broken anchor in {link}"
    yield from check_examples(path, text)


def check(changed=None):
    paired = {path for pair in PAIRS for path in pair}
    for page in sorted((ROOT / "docs").rglob("*.md")):
        path = page.relative_to(ROOT)
        if path not in paired:
            yield from check_page(path, page.read_text(encoding="utf-8"))
    for english, chinese in PAIRS:
        if not (ROOT / english).is_file() or not (ROOT / chinese).is_file():
            yield f"Missing documentation counterpart in {english} and {chinese}"
            continue
        if changed is not None and (english in changed) != (chinese in changed):
            yield f"Update {english} and {chinese} together"
        en, zh = [(ROOT / path).read_text(encoding="utf-8") for path in (english, chinese)]
        for path, text, other in [(english, en, chinese), (chinese, zh, english)]:
            switch = Path(os.path.relpath(other, path.parent)).as_posix()
            if not re.search(r'(?:\]\(|href=")' + re.escape(switch) + r'[)"]', text):
                yield f"{path} needs a language switch to {switch}"
            yield from check_page(path, text)
        if list(examples(en)) != list(examples(zh)):
            yield f"Examples differ between {english} and {chinese}"
        if inline_commands(en) != inline_commands(zh):
            yield f"Inline commands or options differ between {english} and {chinese}"
        headings = [re.findall(r"^(#+) ", prose(t), re.M) for t in (en, zh)]
        if headings[0] != headings[1]:
            yield f"Heading levels differ between {english} and {chinese}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Compare README file changes against a Git commit")
    args = parser.parse_args()
    changed = None
    if args.base:
        paths = [str(path) for pair in PAIRS for path in pair]
        def git(*command):
            return subprocess.check_output(["git", *command, "--", *paths], cwd=ROOT, text=True).splitlines()
        changed = set(map(Path, git("diff", "--name-only", "--no-renames", args.base)
                          + git("ls-files", "--others", "--exclude-standard")))
    errors = list(check(changed))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(PAIRS)} bilingual pairs and local documentation")
