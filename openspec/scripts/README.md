# Scripts

`change_issues.py` keeps pending OpenSpec changes as GitHub issues and ports them back. Run it from the root of the
repository. `post openspec/changes/<name> --title "<title>"` opens the issue of a change, `post openspec/changes/<name>
<issue>` updates it after the change is edited, and `port <issue>` writes `openspec/changes/<name>/` from an issue.
