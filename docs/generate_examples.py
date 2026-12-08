"""Generate the example pages and their navigation from the example scripts.

Each script in `docs/examples` becomes a page. Its docstring gives the title and the introduction, and each `# %%` cell
gives a block of text and a block of code. markdown-exec runs the code at build time, in one session per page, so a
failing example fails the strict build. Scripts at the top of `docs/examples` are listed first. Each subdirectory with
its own `README.md` becomes a section, headed by that README.
"""

import re
from pathlib import Path

import mkdocs_gen_files

EXAMPLES = Path('docs', 'examples')
TARGET = Path('generated', 'examples')
UNDERLINE = re.compile(r'^(=+|-+)$')
CELL = re.compile(r'^# %%[^\n]*\n', flags=re.MULTILINE)
FENCE = '```'
SETUP = "import sys\nsys.path.insert(0, 'docs')\nfrom example_runner import run\n"


def _convert_headings(lines: list[str]) -> list[str]:
    """Turn underlined headings into Markdown headings.

    Args:
        lines: The lines of text to convert.

    Returns:
        The lines, with each underlined heading replaced by a Markdown heading.
    """
    converted: list[str] = []
    for line in lines:
        match = UNDERLINE.match(line.strip())
        if match and converted and converted[-1].strip():
            level = '#' if match.group(1).startswith('=') else '##'
            converted[-1] = f'{level} {converted[-1].strip()}'
        else:
            converted.append(line)
    return converted


def _split_script(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a script into its docstring and its cells.

    Args:
        text: The source of the script.

    Returns:
        The docstring, and the text and code of each cell.
    """
    docstring, _, body = text.lstrip().removeprefix('"""').partition('"""')
    cells = []
    for chunk in CELL.split(body):
        lines = chunk.splitlines()
        text_lines = []
        while lines and lines[0].startswith('#'):
            text_lines.append(lines.pop(0).removeprefix('#').removeprefix(' '))
        cells.append(('\n'.join(_convert_headings(text_lines)).strip(), '\n'.join(lines).strip()))
    return docstring.strip(), cells


def _write_page(script: Path) -> tuple[str, str]:
    """Write the page of one script.

    Args:
        script: The example script.

    Returns:
        The title of the page and its path relative to the examples index.
    """
    docstring, cells = _split_script(script.read_text(encoding='utf-8'))
    intro = _convert_headings(docstring.splitlines()) or [script.stem]
    if not intro[0].startswith('# '):
        intro[0] = f'# {intro[0]}'
    title = intro[0].removeprefix('# ')
    relative = script.relative_to(EXAMPLES).with_suffix('.md')
    session = relative.with_suffix('').as_posix().replace('/', '-')
    blocks = [
        '\n'.join(intro),
        f'{FENCE}python exec="1" session="{session}"\n{SETUP}{FENCE}',
    ]
    for text, code in cells:
        if text:
            blocks.append(text)
        if code:
            blocks.append(f'{FENCE}python\n{code}\n{FENCE}')
            run_code = f'print(run({code!r}, globals()))'
            blocks.append(f'{FENCE}python exec="1" session="{session}" html="1"\n{run_code}\n{FENCE}')
    page = TARGET / relative
    with mkdocs_gen_files.open(page, 'w') as file:
        file.write('\n\n'.join(blocks) + '\n')
    mkdocs_gen_files.set_edit_path(page, Path('..') / script)
    return title, relative.as_posix()


def _read_heading(readme: Path) -> tuple[str, str]:
    """Read the heading of a README and the text after it.

    Args:
        readme: The README file.

    Returns:
        The heading without its `#` marker, and the rest of the text.
    """
    heading, _, rest = readme.read_text(encoding='utf-8').partition('\n')
    return heading.lstrip('#').strip(), rest.strip()


def main() -> None:
    """Write every example page, the examples index and the examples navigation."""
    title, intro = _read_heading(EXAMPLES / 'README.md')
    index = [f'# {title}', intro]
    summary = ['* [Overview](index.md)']
    for script in sorted(EXAMPLES.glob('*.py')):
        page_title, page = _write_page(script)
        index.append(f'- [{page_title}]({page})')
        summary.append(f'* [{page_title}]({page})')
    for readme in sorted(EXAMPLES.glob('*/README.md')):
        heading, text = _read_heading(readme)
        index += [f'## {heading}', text]
        summary.append(f'* {heading}')
        for script in sorted(readme.parent.glob('*.py')):
            page_title, page = _write_page(script)
            index.append(f'- [{page_title}]({page})')
            summary.append(f'    * [{page_title}]({page})')
    with mkdocs_gen_files.open(TARGET / 'index.md', 'w') as file:
        file.write('\n\n'.join(part for part in index if part) + '\n')
    with mkdocs_gen_files.open(TARGET / 'SUMMARY.md', 'w') as file:
        file.write('\n'.join(summary) + '\n')


main()
