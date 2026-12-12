"""Shared fixtures for tests/unit/."""

from __future__ import annotations

import logging

import pytest
from starlette.testclient import TestClient

from jobd.app import build_app


@pytest.fixture
def logs_dir(tmp_path):
    return tmp_path / "logs"


@pytest.fixture
def rooted_app(tmp_path, sample_profiles_yaml, sample_classifier_yaml):
    """An app whose projects table declares roots.

    Separate from `sample_projects_yaml` on purpose: that fixture's exact
    priorities are asserted across tests/test_api.py, so widening it to carry
    roots would couple this feature's tests to every one of those.
    """
    projects = tmp_path / "rooted-projects.yaml"
    projects.write_text(
        "projects:\n"
        "  beta:\n"
        "    priority: 78\n"
        "    roots: ['/home/user/beta']\n"
        "  gamma:\n"
        "    priority: 60\n"
        "    roots: ['/home/user/gamma']\n"
        "  _default: { priority: 40 }\n"
    )
    return build_app(
        db_url=f"sqlite:///{tmp_path}/rooted.db",
        projects_path=projects,
        profiles_path=sample_profiles_yaml,
        classifier_path=sample_classifier_yaml,
        logs_path=tmp_path / "logs",
    )


@pytest.fixture
def rooted_client(rooted_app):
    return TestClient(rooted_app)


@pytest.fixture
def rooted_logs(rooted_client, tmp_path):
    """(client, logs_dir), mirroring the shared `client_logs` pair."""
    return rooted_client, tmp_path / "logs"


class _WorkerRecords(logging.Handler):
    """Every record `jobd.worker` emits, as (level, format string, args, rendered).

    A format string that does not fit its arguments is recorded, not raised, so
    the comparison is what fails on it rather than pytest re-raising a format
    error from its own capture handler.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.seen: list[tuple] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            rendered = record.getMessage()
        except Exception as e:
            rendered = f"<unformattable: {e!r}>"
        self.seen.append((record.levelno, record.msg, record.args, rendered))


@pytest.fixture
def worker_records():
    """The records `jobd.worker` emits during the test, taken by a handler of
    its own at DEBUG with propagation off (so pytest never formats them)."""
    logger = logging.getLogger("jobd.worker")
    handler = _WorkerRecords()
    level, propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield handler.seen
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate
