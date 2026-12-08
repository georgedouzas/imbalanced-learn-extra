"""Keep pending OpenSpec changes as GitHub issues and port them back.

The issue reads as a normal issue: the proposal and the tasks render as Markdown, and the design, the spec deltas,
and the metadata sit in collapsed sections. Every file is wrapped in invisible markers, so the change folder is
restored from the raw text of the issue byte for byte. An issue opened by hand from the template "Planned change"
ports the same way.

Usage:
    python openspec/scripts/change_issues.py port <issue>
    python openspec/scripts/change_issues.py post openspec/changes/<name> [<issue>] [--title <title>]
    python openspec/scripts/change_issues.py render openspec/changes/<name> <out-dir>
    python openspec/scripts/change_issues.py restore openspec/changes/<name> <part.md> [<part.md> ...]

`port` reads the body and the comments of an issue with `gh` and writes `openspec/changes/<name>/`, the name being the
one in the first line of the issue. `post` creates the issue of a change, or with an issue number updates its body
and comments. `render` writes `0.md` for the body and `1.md`, `2.md`, and so on for the comments, and `restore` writes
a change back from such parts.
"""

import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

LIMIT = 60000
FENCE = '`````'
OPEN = '<!-- file: {} -->'
CLOSE = '<!-- end: {} -->'
PATTERN = re.compile(r'(?ms)^<!-- file: (\S+) -->\n(.*?)^<!-- end: \1 -->$')
CODE = re.compile(r'(?s)\A`````[a-z]*\n(.*)`````\n\Z')
NAME = re.compile(r'\*\*OpenSpec change\*\* `([a-z0-9][a-z0-9-]*)`')
SHOWN = ('proposal.md', 'tasks.md')
ORDER = ('proposal.md', 'tasks.md', 'design.md')
CHANGES = Path('openspec/changes')
METADATA = '.openspec.yaml'
LABEL = 'enhancement'


def get_files(folder: Path) -> list[Path]:
    """Return the files of a change, the shown ones first, then the design, the specs, and the metadata."""

    def rank(path: Path) -> tuple[int, str]:
        """Return the place of a file in the issue."""
        name = path.relative_to(folder).as_posix()
        if name in ORDER:
            return ORDER.index(name), name
        return (len(ORDER), name) if name.startswith('specs/') else (len(ORDER) + 1, name)

    return sorted((path for path in folder.rglob('*') if path.is_file()), key=rank)


def get_block(folder: Path, path: Path) -> str:
    """Return the block of one file, open when it is shown and collapsed otherwise."""
    name = path.relative_to(folder).as_posix()
    text = path.read_text()
    if not text.endswith('\n'):
        text += '\n'
    if path.suffix != '.md':
        text = f'{FENCE}{path.suffix.lstrip(".") or "text"}\n{text}{FENCE}\n'
    wrapped = f'{OPEN.format(name)}\n{text}{CLOSE.format(name)}\n'
    if name in SHOWN:
        return wrapped
    if name == 'design.md':
        summary = 'Design'
    elif name.startswith('specs/'):
        summary = f'Spec delta <code>{name}</code>'
    else:
        summary = f'<code>{name}</code>'
    return f'<details>\n<summary>{summary}</summary>\n\n{wrapped}\n</details>\n'


def get_status(folder: Path) -> tuple[int, int]:
    """Return the done and total tasks of a change, counted from its checkboxes as `openspec list` counts them."""
    tasks = folder / 'tasks.md'
    text = tasks.read_text() if tasks.exists() else ''
    done = len(re.findall(r'(?m)^\s*- \[[xX]\]', text))
    return done, done + len(re.findall(r'(?m)^\s*- \[ \]', text))


def render(folder: Path) -> list[str]:
    """Return the body and the comments of the issue of a change."""
    name = folder.name
    done, total = get_status(folder)
    head = (
        f'**OpenSpec change** `{name}` · **{done} of {total} tasks done**\n\n'
        f'> To work on it, run `python openspec/scripts/change_issues.py port <this issue number>`, which writes '
        f'`openspec/changes/{name}/`, then apply it, archive it, and close this issue. Long changes continue in the '
        'comments, in order.\n'
    )
    parts, current = [], head
    for path in get_files(folder):
        block = get_block(folder, path)
        if len(block) > LIMIT:
            error_msg = f'{path} renders to {len(block)} characters, above the limit of {LIMIT}.'
            raise SystemExit(error_msg)
        if len(current) + len(block) + 1 > LIMIT:
            parts.append(current)
            current = ''
        current += '\n' + block
    parts.append(current)
    return parts


def restore(texts: list[str], folder: Path) -> list[str]:
    """Write every file held by the parts of an issue into the change folder and return their names."""
    names = []
    for match in PATTERN.finditer('\n'.join(text.replace('\r\n', '\n') for text in texts)):
        name, text = match.group(1), match.group(2)
        code = CODE.match(text)
        if not name.endswith('.md') and code:
            text = code.group(1)
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        names.append(name)
    return names


def run_gh(*arguments: str) -> str:
    """Return the output of a `gh` command, stopping with its error when it fails."""
    executable = shutil.which('gh')
    if executable is None:
        error_msg = 'The GitHub command line `gh` is not installed. Install it and log in with `gh auth login`.'
        raise SystemExit(error_msg)
    result = subprocess.run([executable, *arguments], capture_output=True, text=True, check=False)
    if result.returncode:
        raise SystemExit(result.stderr.strip())
    return result.stdout


def get_issue(issue: str) -> list[str]:
    """Return the body and the comments of an issue, in order."""
    data = json.loads(run_gh('issue', 'view', issue, '--json', 'body,comments'))
    return [data['body'], *(comment['body'] for comment in data['comments'])]


def port(issue: str) -> Path:
    """Write the change of an issue into `openspec/changes` and return its folder.

    An issue written by hand from the template may lack the metadata file, which is then created for the
    `spec-driven` schema with the date of today.
    """
    texts = get_issue(issue)
    found = NAME.search(texts[0])
    if found is None:
        error_msg = f'Issue {issue} names no change. Give its first line as **OpenSpec change** `<name>`.'
        raise SystemExit(error_msg)
    folder = CHANGES / found.group(1)
    if folder.exists():
        error_msg = f'{folder} exists already. Archive or remove it before porting issue {issue}.'
        raise SystemExit(error_msg)
    if not restore(texts, folder):
        error_msg = f'Issue {issue} holds no file between file and end markers.'
        raise SystemExit(error_msg)
    if not (folder / METADATA).exists():
        (folder / METADATA).write_text(f'schema: spec-driven\ncreated: {dt.datetime.now(dt.UTC).date().isoformat()}\n')
    return folder


def post(folder: Path, issue: str | None, title: str | None) -> str:
    """Create the issue of a change, or update the body and comments of an issue, and return its address.

    Only the comments that hold files of the change are updated or removed, so other comments stay.
    """
    parts = render(folder)
    if issue is None:
        if not title:
            error_msg = 'Give a plain title that says what the change does, with --title.'
            raise SystemExit(error_msg)
        address = run_gh('issue', 'create', '--title', title, '--label', LABEL, '--body', parts[0]).strip()
        issue = address.rsplit('/', 1)[-1]
    else:
        run_gh('issue', 'edit', issue, '--body', parts[0])
        address = issue
    repository = run_gh('repo', 'view', '--json', 'nameWithOwner', '--jq', '.nameWithOwner').strip()
    listing = json.loads(run_gh('api', f'repos/{repository}/issues/{issue}/comments'))
    comments = [comment['id'] for comment in listing if PATTERN.search(comment['body'].replace('\r\n', '\n'))]
    for index, part in enumerate(parts[1:]):
        if index < len(comments):
            run_gh('api', '-X', 'PATCH', f'repos/{repository}/issues/comments/{comments[index]}', '-f', f'body={part}')
        else:
            run_gh('issue', 'comment', issue, '--body', part)
    for extra in comments[len(parts) - 1 :]:
        run_gh('api', '-X', 'DELETE', f'repos/{repository}/issues/comments/{extra}')
    return address


def main(arguments: list[str]) -> None:
    """Run one command of the script."""
    command, target, *rest = arguments
    if command == 'port':
        folder = port(target)
        sys.stdout.write(f'{folder}\n')
    elif command == 'post':
        title = rest[rest.index('--title') + 1] if '--title' in rest else None
        issue = next((value for value in rest if value.isdigit()), None)
        sys.stdout.write(f'{post(Path(target), issue, title)}\n')
    elif command == 'render':
        out = Path(rest[0])
        out.mkdir(parents=True, exist_ok=True)
        for index, part in enumerate(render(Path(target))):
            (out / f'{index}.md').write_text(part)
    else:
        names = restore([Path(part).read_text() for part in rest], Path(target))
        sys.stdout.write(''.join(f'{name}\n' for name in names))


if __name__ == '__main__':
    main(sys.argv[1:])
