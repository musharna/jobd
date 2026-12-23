"""tests/conftest.py must import the MCP client under the real stderr."""

import inspect
import sys

import pytest
from mcp.client.stdio import stdio_client


def test_the_mcp_client_keeps_a_stderr_that_outlives_the_session():
    """The library stores the sys.stderr of its first import. pytest's closes with
    the session, and mutmut runs several sessions in one process, so a server
    started in a later one died on a closed file."""
    if sys.stderr is sys.__stderr__:
        pytest.skip("pytest -s keeps the real stderr, so there is nothing to tell apart")
    default = inspect.signature(stdio_client).parameters["errlog"].default
    assert default is sys.__stderr__
