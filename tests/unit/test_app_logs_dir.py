"""build_app with a job-log directory it cannot create.

`main.run` reaches this through JOBD_LOGS_DIR (tests/test_audit_optionaldeps.py
covers that spelling). Here: a `logs_path` passed in code is named as such,
and the refusal comes before the database is opened, so it leaves neither a
database file nor a pooled connection behind.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from jobd.app import build_app


def test_an_uncreatable_logs_path_is_named_before_the_database_is_opened(
    tmp_path, monkeypatch, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    monkeypatch.delenv("JOBD_LOGS_DIR", raising=False)
    config = {
        "projects_path": sample_projects_yaml,
        "profiles_path": sample_profiles_yaml,
        "classifier_path": sample_classifier_yaml,
    }

    # Positive control: a creatable logs_path builds an app that serves, and
    # the database it was given is created.
    ok_db = tmp_path / "ok.db"
    app = build_app(db_url=f"sqlite:///{ok_db}", logs_path=tmp_path / "logs", **config)
    with TestClient(app) as c:
        assert c.get("/jobs").json() == []
    assert ok_db.is_file() and (tmp_path / "logs").is_dir()

    blocker = tmp_path / "a-file"
    blocker.write_text("")
    logs = blocker / "logs"
    bad_db = tmp_path / "bad.db"
    with pytest.raises(SystemExit) as stopped:
        build_app(db_url=f"sqlite:///{bad_db}", logs_path=logs, **config)
    message = str(stopped.value.code)
    assert message.startswith(f"jobd: cannot create the job-log directory {logs} (")
    assert "logs_path" in message
    assert "JOBD_LOGS_DIR" not in message
    assert not bad_db.exists()
