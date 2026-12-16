"""Entry point: `jobd` after install, or `python -m jobd.main`."""

import argparse
import logging
import os
from pathlib import Path
from urllib.parse import unquote_to_bytes

import uvicorn
from sqlalchemy.engine import make_url

from jobd import __version__
from jobd.app import build_app
from jobd.auth import assert_auth_configured
from jobd.envnum import env_number

_SQLITE_PREFIX = "sqlite:///"
_DEFAULT_CONFIG_DIR = "/app/config"
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8765


def default_db_url() -> str:
    """Where the broker keeps its database when JOBD_DB_URL is unset.

    The Dockerfile sets JOBD_DB_URL explicitly, so this default is reached only
    by a bare `pip install jobd` — which is precisely what the README quickstart
    tells a new user to do. It used to be the container's own `/app/data`, a
    path that does not exist on a normal machine and that SQLite will not
    create, so `jobd` with no configuration crashed on boot with an opaque
    "unable to open database file". Honour XDG_DATA_HOME so the location is
    predictable and per-user.

    A path with a `?` in it cannot be written as a database URL: SQLAlchemy
    reads everything from the `?` on as options, so the broker would open a
    different file. That is refused, naming the path, rather than misread.
    """
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    path = base / "jobd" / "jobd.db"
    if "?" in str(path):
        raise SystemExit(
            f"jobd: the default database path {path} has a '?' in it, which a database\n"
            f"  URL cannot carry (everything after it is read as options).\n"
            f"  Set JOBD_DB_URL to a path without one, e.g.\n"
            f"    JOBD_DB_URL=sqlite:////var/lib/jobd/jobd.db jobd"
        )
    return f"{_SQLITE_PREFIX}{path}"


def ensure_sqlite_parent(db_url: str) -> None:
    """Create the directory a SQLite file lives in, or fail with a usable error.

    SQLite does not create missing parent directories — it reports "unable to
    open database file" and leaves you to guess which of the path, the
    permissions, or the driver is at fault. Non-SQLite URLs (Postgres et al.)
    have no local directory and are left alone.
    """
    path = _sqlite_file(db_url)
    if path is None:
        return

    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(
            f"jobd: cannot create the database directory {parent} ({exc.strerror}).\n"
            f"  Set JOBD_DB_URL to a writable location, e.g.\n"
            f"    JOBD_DB_URL=sqlite:///$HOME/.local/share/jobd/jobd.db jobd"
        ) from exc


def _sqlite_file(db_url: str) -> Path | None:
    """The file SQLite will open for `db_url`, or None when it opens none.

    The URL is read by SQLAlchemy, as `build_app` reads it, so every SQLite
    spelling counts (`sqlite+pysqlite:///...` too), and the file name is the one
    SQLAlchemy's driver hands to SQLite. With `uri=true` that name is a SQLite
    URI when it starts with `file:`, and the file is its percent-decoded path;
    otherwise it is a plain file name. None for a URL of another database, an
    in-memory database (which `build_app` refuses) and a temporary one.
    """
    url = make_url(db_url)
    if url.get_backend_name() != "sqlite":
        return None
    if not url.database or url.database == ":memory:" or url.query.get("mode") == "memory":
        return None
    (filename,), opts = url.get_dialect()().create_connect_args(url)
    if not opts.get("uri") or not filename.startswith("file:"):
        return Path(url.database)
    # https://sqlite.org/uri.html: an authority, if any, is empty or localhost;
    # the path runs to the first `?` or `#` and is percent-decoded.
    rest = filename[len("file:") :]
    if rest.startswith("//"):
        authority, slash, rest = rest[2:].partition("/")
        if authority not in ("", "localhost"):
            return None  # SQLite refuses it before it opens anything
        rest = slash + rest
    for stop in "?#":
        rest = rest.split(stop, 1)[0]
    decoded = os.fsdecode(unquote_to_bytes(rest))
    if not decoded or decoded == ":memory:":
        return None
    return Path(decoded)


def _bind_host() -> str:
    """JOBD_HOST, or loopback when it is unset or blank.

    A blank value must not reach uvicorn: asyncio binds `""` on every
    interface, while `assert_auth_configured` reads a blank JOBD_HOST as
    loopback, so an unauthenticated, ACL-less broker would have started on
    0.0.0.0 past the check that exists to refuse it.
    """
    return os.environ.get("JOBD_HOST", "").strip() or _DEFAULT_HOST


def _bind_port() -> int:
    """JOBD_PORT as a TCP port, or the default when it is unset or blank."""
    port = env_number("JOBD_PORT", _DEFAULT_PORT, int)
    if not 0 <= port <= 65535:
        raise ValueError(
            f"JOBD_PORT={os.environ['JOBD_PORT'].strip()!r} is not a TCP port: write one "
            f"from 1 to 65535, or unset it for the default, {_DEFAULT_PORT}"
        )
    return port


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="jobd",
        description=(
            "jobd broker daemon. Takes no positional arguments; "
            "configuration is via environment variables."
        ),
        epilog=(
            "Environment:\n"
            "  JOBD_CONFIG_DIR  directory containing projects.yaml / profiles.yaml / "
            "classifier.yaml (default: /app/config)\n"
            "  JOBD_DB_URL      SQLAlchemy URL for the jobd database (default:\n"
            "                   sqlite:///$XDG_DATA_HOME/jobd/jobd.db, falling back to\n"
            "                   ~/.local/share/jobd/jobd.db. The directory is created on\n"
            "                   boot. The Docker image overrides this to /app/data.)\n"
            "  JOBD_HOST        host/interface uvicorn binds to (default: 127.0.0.1; "
            "set to a tailscale IP in production)\n"
            "  JOBD_PORT        port to bind (default: 8765)\n"
            "  JOBD_LOGS_DIR    per-job stdout/stderr log directory (default: ./logs)\n"
            "  JOBD_STATE_DIR   mutable broker state, incl. the runtime project-priority\n"
            "                   overlay written by `job projects set/nudge` (default: the\n"
            "                   SQLite DB's directory). MUST be writable; the config dir is\n"
            "                   git-owned and mounted read-only, so it is never used for this.\n"
            "  JOBD_DB_POOL_SIZE / JOBD_DB_MAX_OVERFLOW\n"
            "                   SQLAlchemy pool sizing (defaults: 20 / 60)\n"
            "\n"
            "For the CLI client see `job --help` (separate entry point)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"jobd {__version__}")
    return parser.parse_args(argv)


def run() -> None:
    _parse_args()
    logging.basicConfig(level=logging.INFO)
    assert_auth_configured()
    # Every variable is read, and refused if it is wrong, before anything is
    # created on disk or opened.
    config_dir = os.environ.get("JOBD_CONFIG_DIR", "")
    if not config_dir.strip():
        config_dir = _DEFAULT_CONFIG_DIR
    host = _bind_host()
    port = _bind_port()
    db_url = os.environ.get("JOBD_DB_URL", "").strip() or default_db_url()
    ensure_sqlite_parent(db_url)
    app = build_app(
        db_url=db_url,
        projects_path=f"{config_dir}/projects.yaml",
        profiles_path=f"{config_dir}/profiles.yaml",
        classifier_path=f"{config_dir}/classifier.yaml",
    )
    # proxy_headers=False, explicitly (audit 2026-07-25 S-3). uvicorn defaults
    # it to True, which lets a request from a trusted peer REWRITE
    # request.client.host out of X-Forwarded-For — and that is the exact value
    # jobd's tailnet source-IP ACL makes its decision on (auth.py
    # TailnetACLMiddleware). Today this is inert: uvicorn only trusts the
    # header from a 127.0.0.1 peer, and the shipped deployment binds directly
    # to a tailscale IP under network_mode: host, so a remote peer is never
    # loopback. It stops being inert the moment anyone puts a TLS-terminating
    # reverse proxy on localhost in front of the broker — a normal thing to do
    # — at which point the ACL silently degrades from "who connected" to
    # "what header did they send". Turning it off keeps the ACL's input the
    # real socket peer, always.
    uvicorn.run(
        app,
        host=host,
        port=port,
        proxy_headers=False,
    )


if __name__ == "__main__":
    run()
