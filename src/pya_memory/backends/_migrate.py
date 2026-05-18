"""Shared migration helpers.

Each backend has its own `migrations/NNN_<name>.sql` directory and its own
DDL dialect, but the discovery shape is identical: numbered files, applied
in order, recorded in a `pya_memory_schema_version` table.

This module owns discovery + statement-splitting; each backend owns the
actual `apply` step because acquiring a serialising lock and running DDL
inside a transaction is dialect-specific.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import files

_FILENAME_RE = re.compile(r"^(\d+)_([a-z0-9_]+)\.sql$")

# Strip /* ... */ block comments and -- line comments before splitting on `;`.
# Our migration files don't use semicolons inside string literals, so a regex
# strip is enough — keep migration SQL boring.
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    sql: str


def discover(package: str) -> list[Migration]:
    """Return the migrations bundled under `package`, sorted by version asc.

    `package` is the importable name of the dir holding the SQL files,
    e.g. `pya_memory.backends.sqlite.migrations`. Files must be named
    `<version>_<name>.sql` with `version` a positive integer and `name`
    lower-snake-case. Other files are ignored.
    """
    out: list[Migration] = []
    root = files(package)
    for entry in root.iterdir():
        if not entry.is_file():
            continue
        m = _FILENAME_RE.match(entry.name)
        if not m:
            continue
        out.append(
            Migration(
                version=int(m.group(1)),
                name=m.group(2),
                sql=entry.read_text(encoding="utf-8"),
            )
        )
    out.sort(key=lambda mi: mi.version)
    seen: set[int] = set()
    for mi in out:
        if mi.version in seen:
            raise RuntimeError(
                f"duplicate migration version {mi.version} in {package}"
            )
        seen.add(mi.version)
    return out


def split_statements(sql: str) -> list[str]:
    """Split a migration script into individual statements.

    Strips line + block comments, then splits on `;`. Migration files are
    author-controlled DDL — we deliberately don't try to be a real SQL
    parser. Keep semicolons out of string literals.
    """
    sql = _BLOCK_COMMENT_RE.sub("", sql)
    sql = _LINE_COMMENT_RE.sub("", sql)
    return [s.strip() for s in sql.split(";") if s.strip()]
