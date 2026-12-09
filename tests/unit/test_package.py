"""Packaging checks independent of benchmark behavior."""

import importlib.metadata
import subprocess
import sys


def test_installed_version() -> None:
    import contextra

    assert contextra.__version__ == importlib.metadata.version("contextra")


def test_import_is_inert() -> None:
    code = """
import socket, threading
def refuse(*args, **kwargs):
    raise AssertionError('import attempted external activity')
class ForbiddenSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        refuse()
socket.socket = ForbiddenSocket
threading.Thread.start = refuse
import contextra
assert contextra.__version__ == '0.2.0'
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)
