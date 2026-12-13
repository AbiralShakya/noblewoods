"""Portable JSON and diagnostics for generated studies."""

import json
import re
import socket
from pathlib import Path

_URL = re.compile(r"https?://[^\s<>\"']+")
_FILESYSTEM = re.compile(r"""(?<![\w/.:])(?:/{1,2}(?!/)[\w.~+-][^\s<>\"'(),;\]]*|"""
                         r"""(?:[A-Za-z]:[\\/]|\\\\)[^\s<>\"'(),;\]]+)""")
_PRIVATE_HOST = re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.(?:local|internal|localhost|lan)(?![\w.-])", re.IGNORECASE)


def _local_host():
    return re.compile(r"(?<![\w.-])" + re.escape(socket.gethostname()) + r"(?![\w.-])", re.IGNORECASE)


def portable_diagnostic(value, root=None):
    """Keep diagnostics actionable while replacing local file and host references."""
    text = " ".join(str(value).splitlines())
    if root is not None:
        text = text.replace(str(Path(root).resolve()) + "/", "")
    return _local_host().sub("<local host>", _PRIVATE_HOST.sub("<local host>", _FILESYSTEM.sub("<local file>", text)))


def portable_json(value):
    def check(item):
        if isinstance(item, str):
            reference = _URL.sub("", item)
            if _FILESYSTEM.search(reference):
                raise ValueError("study artifact contains an absolute filesystem reference")
            if _PRIVATE_HOST.search(item) or _local_host().search(item):
                raise ValueError("study artifact contains a local host reference")
        elif isinstance(item, dict):
            for key, element in item.items():
                check(key)
                check(element)
        elif isinstance(item, (list, tuple)):
            for element in item:
                check(element)

    check(value)
    return json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n"
