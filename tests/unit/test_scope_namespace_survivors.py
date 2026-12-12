"""`scope_namespace`: only a trailing `/` is stripped from the broker URL.

A whole-module mutation sweep of `job_worker` (#189) left stripping other
characters as well alive (it ran out of time in the local run): every test URL
ended in a digit or a slash, so a URL whose host ends in `X` (stripped before
it is lowercased) was never hashed.
"""

from __future__ import annotations

import hashlib

import jobd.worker.job_worker as jw


def _ns(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def test_case_space_and_trailing_slashes_do_not_change_the_namespace_and_the_host_does():
    assert jw.scope_namespace(" http://BOX/ ") == _ns("http://box")
    assert jw.scope_namespace("http://box//") == _ns("http://box")
    assert jw.scope_namespace("http://BO") != jw.scope_namespace("http://BOX")
