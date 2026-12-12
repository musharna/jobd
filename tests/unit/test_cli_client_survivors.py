"""`_client`: the broker client every `job` command opens.

The nightly mutation run (#189) found no test that calls it (every command
test replaces it), so a client built without `BASE`, which falls back to
`JOBD_URL` read again or to the default, was observed by nothing. `BASE` and
`JOBD_URL` differ here, so only the URL the module resolved compares equal.
"""

from __future__ import annotations

import job_cli.cli as cli_mod
from jobd.client import JobdClient


def test_the_client_talks_to_the_url_the_module_resolved(monkeypatch) -> None:
    monkeypatch.setattr(cli_mod, "BASE", "http://resolved.example:9000/")
    monkeypatch.setenv("JOBD_URL", "http://changed-since-import.example:1")
    with cli_mod._client() as c:
        assert type(c) is JobdClient
        assert c.base_url == "http://resolved.example:9000"
