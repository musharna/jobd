"""`_adopt_tags`: adoption is advertised on Linux only.

A whole-module mutation sweep of `job_worker` (#189) left the platform test
alive (1 of 5): the suite runs on Linux, so `... or True` (advertise
everywhere, and a macOS worker is handed jobs it cannot adopt) passed.
"""

from __future__ import annotations

import sys

import jobd.worker.job_worker as jw
from jobd import procident


def test_linux_advertises_adoption_and_other_platforms_do_not(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert jw._adopt_tags() == [procident.ADOPT_WORKER_TAG]
    monkeypatch.setattr(sys, "platform", "darwin")
    assert jw._adopt_tags() == []
    monkeypatch.setattr(sys, "platform", "win32")
    assert jw._adopt_tags() == []
