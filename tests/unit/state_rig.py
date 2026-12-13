"""A real SQLite database for driving `jobd.broker.state`'s helpers directly.

Each helper takes a SQLAlchemy session and job rows, so the tests build the
schema with `init_db` on a file in `tmp_path` and call the helper on a session,
then read the rows back on a FRESH session (a separate connection), so what is
compared is what was written, never the ORM's cached copy.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from jobd.db import Job, Worker, init_db

# A fixed instant, far from now, for rows whose times only need to exist.
T0 = datetime(2026, 1, 2, 3, 4, 5)


def now_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


# The instant the frozen clock reads, as naive UTC (how the broker stores times).
FROZEN = datetime(2026, 6, 7, 8, 9, 10, 500000)


class FrozenDatetime(datetime):
    """`datetime` whose `now(tz)` is FROZEN, converted to `tz` the way the real
    one converts the real clock: `now(UTC)` is FROZEN in UTC, `now()` is FROZEN
    in the process's local zone. So a mutant that drops the `UTC` argument
    reads a different wall time whenever the local zone is not UTC."""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        ts = FROZEN.replace(tzinfo=UTC).timestamp()
        return datetime.fromtimestamp(ts, tz)


def freeze_state_clock(monkeypatch):
    """Generator for a fixture: replace `jobd.broker.state.datetime` (the name the
    module calls) with FrozenDatetime and put the process in UTC+14, so local and
    UTC wall times differ by 14 h. Yields FROZEN; restores the zone after."""
    import time

    import jobd.broker.state as state_mod

    monkeypatch.setattr(state_mod, "datetime", FrozenDatetime)
    monkeypatch.setenv("TZ", "Etc/GMT-14")
    time.tzset()
    try:
        yield FROZEN
    finally:
        monkeypatch.undo()
        time.tzset()


class StateDB:
    def __init__(self, tmp_path) -> None:
        self.engine = create_engine(f"sqlite:///{tmp_path}/state.db")
        init_db(self.engine)

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def add_job(self, **values) -> int:
        row = {
            "project": "proj",
            "priority": 50,
            "state": "queued",
            "cmd_json": json.dumps(["true"]),
            "cwd": "/tmp",
            "submitted_at": T0,
        }
        if "depends_on" in values:
            values["depends_on_json"] = json.dumps(values.pop("depends_on"))
        row.update(values)
        with self.session() as s:
            job = Job(**row)
            s.add(job)
            s.commit()
            return job.id

    def add_worker(self, host: str, last_heartbeat: datetime, **values) -> None:
        with self.session() as s:
            s.add(Worker(host=host, last_heartbeat=last_heartbeat, **values))
            s.commit()

    def job(self, job_id: int) -> Job:
        with self.session() as s:
            return s.execute(select(Job).where(Job.id == job_id)).scalar_one()

    def row(self, job_id: int, *cols: str) -> tuple:
        j = self.job(job_id)
        return tuple(getattr(j, c) for c in cols)
