"""tests/conftest.py must import the MCP client under the real stderr."""

import inspect
import sys

from mcp.client.stdio import stdio_client


def test_the_mcp_client_keeps_a_stderr_that_outlives_the_session():
    """The library stores the sys.stderr of its first import. pytest's closes with
    the session, and mutmut runs several sessions in one process, so a server
    started in a later one died on a closed file."""
    default = inspect.signature(stdio_client).parameters["errlog"].default
    assert default is sys.__stderr__
    assert sys.stderr is not sys.__stderr__  # control: pytest's own is a different one
