"""Hugging Face model references and the errors a Hub lookup can end in.

A reference is what a person pastes: ``org/repo``, ``org/repo@revision``, or a link to the repository or to its
``config.json`` on huggingface.co. :func:`parse_hub_reference` turns it into a repository id and a revision, and refuses
everything else, so no request ever goes to an address taken from the input: ``workloads.hf`` builds each URL itself
from the two validated parts.

Every error is one sentence for the person who typed the reference. None carries a token, a header or a local path.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
from http import HTTPStatus
from http.client import HTTPException
from typing import NamedTuple, Optional

__all__ = ["HUB_HOST", "HubAccessError", "HubError", "HubNotFoundError", "HubReference", "HubReferenceError",
           "HubResponseError", "HubUnavailableError", "hub_error", "is_hub_repo_id", "looks_like_url",
           "parse_hub_reference"]

HUB_HOST = "huggingface.co"
MAX_REFERENCE_CHARS = 512
# REPO_ID_REGEX in huggingface_hub v2.6.0 limits the repository name segment.
_HUB_REPO_NAME_MAX_LENGTH = 96
_REVISION = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+/-]{0,199}")
_FILE_PAGES = {"blob", "resolve", "raw"}        # /org/repo/<page>/<revision>/<file>
_OTHER_SECTIONS = {"datasets": "a dataset", "spaces": "a Space", "papers": "a paper", "collections": "a collection",
                   "docs": "documentation", "blog": "a blog post", "api": "an API address"}


class HubError(Exception):
    """A model reference that could not be turned into a configuration. ``status`` is the matching HTTP status."""

    code = "hub_error"
    status = int(HTTPStatus.BAD_GATEWAY)
    retryable = False


class HubReferenceError(HubError, ValueError):
    code, status = "invalid_reference", int(HTTPStatus.BAD_REQUEST)


class HubResponseError(HubError, ValueError):
    """The Hub answered with something that is not a usable model configuration."""

    code, status = "invalid_config", int(HTTPStatus.BAD_REQUEST)


class HubAccessError(HubError, PermissionError):
    code, status = "gated", int(HTTPStatus.FORBIDDEN)


class HubNotFoundError(HubError, FileNotFoundError):
    code, status = "not_found", int(HTTPStatus.NOT_FOUND)


class HubUnavailableError(HubError, ConnectionError):
    code, status, retryable = "unavailable", int(HTTPStatus.SERVICE_UNAVAILABLE), True


class HubReference(NamedTuple):
    repo_id: str
    revision: Optional[str] = None

    def __str__(self) -> str:
        return f"{self.repo_id}@{self.revision}" if self.revision else self.repo_id


def is_hub_repo_id(source: str) -> bool:
    """Recognize a namespaced Hub ID without looking at files or contacting the Hub."""
    namespace, slash, name = source.partition("/")
    return (bool(slash) and all(re.fullmatch(r"\w(?:[\w.-]*\w)?", part, re.ASCII) for part in (namespace, name))
            and namespace.lower() not in {HUB_HOST, "hf.co"} and len(name) <= _HUB_REPO_NAME_MAX_LENGTH
            and "--" not in source and ".." not in source and not name.endswith(".git"))


def looks_like_url(source: str) -> bool:
    """True for anything that names a scheme or the Hub's host, which is then never tried as a local path."""
    text = source.strip()
    return bool(re.match(r"[A-Za-z][A-Za-z0-9+.-]+:/|//", text)) or _without_scheme(text) is not None


def _without_scheme(text: str) -> Optional[str]:
    """The path after a bare ``huggingface.co/``, which browsers show without its scheme."""
    head, slash, rest = text.partition("/")
    return rest if slash and head.lower() == HUB_HOST else None


def _quoted(text: str) -> str:
    return repr(text if len(text) <= 80 else text[:77] + "...")


def _checked(repo_id: str, revision: Optional[str], shown: str) -> HubReference:
    if not is_hub_repo_id(repo_id):
        raise HubReferenceError(f"{_quoted(shown)} is not a Hugging Face model; give org/repo, such as Qwen/Qwen3-8B, "
                                f"or its https://{HUB_HOST} link")
    if revision is not None and (not _REVISION.fullmatch(revision) or ".." in revision or "//" in revision
                                 or revision.endswith(("/", "."))):
        raise HubReferenceError(f"{_quoted(revision)} is not a Hugging Face revision; give a branch, a tag or a commit")
    return HubReference(repo_id, revision)


def _parse_url(text: str) -> HubReference:
    bare = _without_scheme(text)
    try:
        url = urllib.parse.urlsplit(text if bare is None else f"https://{HUB_HOST}/{bare}")
        host, port = url.hostname, url.port
    except ValueError:
        raise HubReferenceError(f"{_quoted(text)} is not a valid link") from None
    if url.scheme.lower() != "https" or host != HUB_HOST or port is not None or "@" in url.netloc:
        raise HubReferenceError(f"Only https://{HUB_HOST} links can be imported")
    parts = [urllib.parse.unquote(part) for part in url.path.split("/") if part]
    if any(part in {".", ".."} or "\\" in part or not part.isprintable() for part in parts):
        raise HubReferenceError("The link contains a relative path")
    if parts and parts[0].lower() in _OTHER_SECTIONS:
        raise HubReferenceError(f"The link is to {_OTHER_SECTIONS[parts[0].lower()]} on Hugging Face, not to a model")
    if len(parts) < 2:
        raise HubReferenceError(f"The link names no model; it should look like https://{HUB_HOST}/org/repo")
    if "@" in parts[1] and len(parts) == 2:         # org/repo@revision pasted after the host
        return _parse_id("/".join(parts))
    repo_id, rest = "/".join(parts[:2]), parts[2:]
    if not rest:
        return _checked(repo_id, None, repo_id)
    page, rest = rest[0], rest[1:]
    if page in {"tree", "commit"} and len(rest) == 1:
        return _checked(repo_id, rest[0], repo_id)
    if page in _FILE_PAGES and len(rest) >= 2:
        if rest[1:] != ["config.json"]:
            raise HubReferenceError("The link is to another file; link the repository or its config.json")
        return _checked(repo_id, rest[0], repo_id)
    raise HubReferenceError(f"Link the repository itself (https://{HUB_HOST}/org/repo) or its config.json")


def _parse_id(text: str) -> HubReference:
    repo_id, at, revision = text.partition("@")
    if at and not revision:
        raise HubReferenceError("No revision follows the @; give a branch, a tag or a commit")
    return _checked(repo_id, revision if at else None, text)


def parse_hub_reference(source: str) -> HubReference:
    """The repository and revision a reference names; :class:`HubReferenceError` says what is wrong with any other."""
    if not isinstance(source, str):
        raise HubReferenceError("A model reference must be text")
    text = source.strip()
    if not text:
        raise HubReferenceError(f"Enter a Hugging Face model, such as Qwen/Qwen3-8B, or its https://{HUB_HOST} link")
    if len(text) > MAX_REFERENCE_CHARS or not text.isprintable() or re.search(r"\s", text):
        raise HubReferenceError("A model reference is one name or link, without spaces")
    text = text.rstrip("/")
    return _parse_url(text) if looks_like_url(text) else _parse_id(text)


def _header(error: urllib.error.HTTPError, name: str) -> str:
    return str((error.headers or {}).get(name) or "")


LOGIN_HINT = "set HF_TOKEN (or run huggingface-cli login)"


def hub_error(error: BaseException, reference: HubReference, *, repository_found: bool = False) -> HubError:
    """The sentence for a failed Hub request. ``repository_found``: an earlier request already saw the repository."""
    repo = reference.repo_id
    if isinstance(error, urllib.error.HTTPError):
        reason, status = _header(error, "X-Error-Code"), error.code
        if status == HTTPStatus.TOO_MANY_REQUESTS:
            return HubUnavailableError(f"Hugging Face is limiting requests from this machine; wait a minute and try "
                                       f"again, or {LOGIN_HINT} for a higher limit")
        if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
            return HubUnavailableError(f"Hugging Face is not answering (HTTP {status}); try again")
        if "Invalid credentials" in _header(error, "X-Error-Message"):
            return HubAccessError("Hugging Face rejected the token in HF_TOKEN; replace it, or unset it for public models")
        if reason == "GatedRepo" or status == HTTPStatus.FORBIDDEN or (
                status == HTTPStatus.UNAUTHORIZED and repository_found):
            return HubAccessError(f"This model is gated. Request access at https://{HUB_HOST}/{repo}, then {LOGIN_HINT}")
        if reason == "RevisionNotFound":
            return HubNotFoundError(f"{repo} has no revision {_quoted(reference.revision or 'main')}; check the branch, "
                                    "tag or commit")
        if status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.NOT_FOUND):
            # The Hub answers 401 for a repository that does not exist and for a private one alike.
            return HubNotFoundError(f"{repo} was not found on Hugging Face; check the spelling. If it is private, "
                                    f"{LOGIN_HINT}")
        return HubResponseError(f"Hugging Face refused the request for {repo} (HTTP {status})")
    timeout = isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)
    if timeout:
        return HubUnavailableError("Hugging Face took too long to answer; try again")
    if isinstance(error, (OSError, HTTPException)):
        return HubUnavailableError("Hugging Face can't be reached; check the network connection and try again")
    return HubResponseError(f"Hugging Face sent an answer for {repo} that could not be read")
