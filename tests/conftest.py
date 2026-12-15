import socket

import pytest

from vgc import config


def _server_up():
    try:
        with socket.create_connection(("localhost", config.SHOWDOWN_PORT), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def showdown():
    """Live tests need `bash scripts/start_showdown.sh` running; they are skipped otherwise (check -rs)."""
    if not _server_up():
        pytest.skip(f"no Showdown server on localhost:{config.SHOWDOWN_PORT}")
