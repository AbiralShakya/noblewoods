"""Discover numeric sites from a distribution's own files."""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import io
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import yaml

STRUCTURED = {".yaml", ".yml", ".json", ".toml", ".csv", ".tsv"}
NUMERIC_TEXT = re.compile(r"(?<![\w.])[-+]?(?:0[xbo][0-9a-f]+|[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9]+)"
                          r"(?:[eE][-+]?[0-9]+)?", re.IGNORECASE)
_ARTIFACT_DIGEST = re.compile(r"'(?:[^'@]+@)?(?:sha256:)?(?:[0-9a-f]{40}|[0-9a-f]{64})'")
HARDWARE_TEXT = {".lib", ".cir", ".sp", ".spice", ".lef", ".def", ".sdc", ".tcl",
                 ".sv", ".v", ".inc", ".mk", ".mod", ".pm", ".scs", ".hjson",
                 ".jsonl", ".ini", ".cfg", ".tbl", ".dat", ".info", ".lis", ".log"}
FREEPDK45_CARD = "silicon/cards/freepdk45/gpdk45nm.m"
# Upstream model identity documented in silicon/cards/freepdk45/NOTICE.
FREEPDK45_CARD_SHA256 = "1cbcca9b670a983666405450f80f067d0c494e98721d963b4c4f0afaca2c4e0f"


@dataclass(frozen=True)
class Site:
    path: str
    key: str
    line: int
    value: str
    context: str
    expression: ast.expr | None = None

    @property
    def identity(self) -> tuple[str, str]:
        return self.path, self.key

    @property
    def fingerprint(self) -> str:
        fields = json.dumps((self.path, self.key, self.value, self.context), ensure_ascii=False)
        return hashlib.sha256(fields.encode("utf-8")).hexdigest()


def is_non_numeric_metadata(site):
    """Recognize documentation, literal labels and format headers without numeric inputs."""
    if site.path.endswith(".py"):
        if site.context.startswith(("Expr(value=Constant(value='", 'Expr(value=Constant(value="')):
            return True
        if isinstance(site.expression, (ast.Tuple, ast.List, ast.Set)):
            return all(
                isinstance(item, ast.Constant)
                and (item.value is None or isinstance(item.value, (bool, str)))
                and not _numeric(item.value)
                for item in site.expression.elts
            )
        return False
    if not site.path.startswith("data/") or not site.path.endswith(".json"):
        return False
    if site.key in {"/schema", "/schema_version"}:
        return True
    if site.path.startswith(("data/openroad/", "data/fastercap/")):
        # Tool and input identities describe the source of observations.
        # Numeric fields in those same records still require provenance.
        return bool(_ARTIFACT_DIGEST.fullmatch(site.value)) and (
            site.key.startswith(("/upstream/", "/provenance/", "/netlist_hashes/"))
            or site.key.endswith(("_digest", "_sha256", "_commit"))
        )
    return False


def _pointer(key):
    return str(key).replace("~", "~0").replace("/", "~1")


def _numeric(value):
    return type(value) in (float, int, complex) or isinstance(value, str) and NUMERIC_TEXT.search(value) is not None


def _python(text, path):
    def fallback(node, key, context):
        if not isinstance(node, ast.Constant):
            yield Site(path, f"{key}/@fallback", node.lineno,
                       _dump_python_site(node), context, node)

    def tests_missing(node):
        if isinstance(node, ast.BoolOp):
            return any(tests_missing(value) for value in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return True
        return isinstance(node, ast.Compare) and (
            any(isinstance(operator, ast.NotIn) for operator in node.ops)
            or any(isinstance(value, ast.Constant) and value.value is None
                   for value in (node.left, *node.comparators))
        )

    def visit(node, key, enclosing, declaration, fallback_branch=False):
        if isinstance(node, ast.stmt):
            enclosing = _dump_python_site(node)
        if isinstance(node, ast.Constant) and _numeric(node.value):
            yield Site(path, key, node.lineno, repr(node.value), enclosing)
        if isinstance(node, ast.arguments):
            for index, default in enumerate(node.defaults):
                yield from fallback(default, f"{key}/defaults/{index}", enclosing)
            for index, default in enumerate(node.kw_defaults):
                if default is not None:
                    yield from fallback(default, f"{key}/kw_defaults/{index}", enclosing)
        elif isinstance(node, ast.Call):
            function = node.func
            if ((isinstance(function, ast.Attribute) and function.attr in {"get", "setdefault", "pop", "getenv"})
                    or (isinstance(function, ast.Name) and function.id in {"getenv", "next"})):
                if len(node.args) > 1:
                    yield from fallback(node.args[1], f"{key}/args/1", enclosing)
            elif isinstance(function, ast.Name) and function.id == "getattr" and len(node.args) > 2:
                yield from fallback(node.args[2], f"{key}/args/2", enclosing)
            for index, keyword in enumerate(node.keywords):
                if keyword.arg in {"default", "default_factory", "fallback"}:
                    yield from fallback(keyword.value, f"{key}/keywords/{index}/value", enclosing)
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for index, alternative in enumerate(node.values[1:], start=1):
                yield from fallback(alternative, f"{key}/values/{index}", enclosing)
        elif isinstance(node, ast.IfExp):
            yield from fallback(node.body, f"{key}/body", enclosing)
            yield from fallback(node.orelse, f"{key}/orelse", enclosing)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            named = any(isinstance(target, ast.Name) and target.id.isupper() for target in targets)
            if node.value is not None and (declaration or named or fallback_branch):
                yield from fallback(node.value, f"{key}/value", enclosing)
        elif isinstance(node, ast.Return) and node.value is not None and fallback_branch:
            yield from fallback(node.value, f"{key}/value", enclosing)
        elif isinstance(node, ast.ClassDef):
            for index, base in enumerate(node.bases):
                yield from fallback(base, f"{key}/bases/{index}", enclosing)
        for field, children in ast.iter_fields(node):
            inner_scope = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef))
            child_declaration = declaration and not inner_scope
            child_fallback = fallback_branch and not inner_scope
            if field == "body" and isinstance(node, (ast.Module, ast.ClassDef)):
                child_declaration = True
            if ((field == "body" and isinstance(node, ast.ExceptHandler))
                    or (field in {"body", "orelse"} and isinstance(node, ast.If) and tests_missing(node.test))):
                child_fallback = True
            if isinstance(children, ast.AST):
                yield from visit(children, f"{key}/{field}", enclosing, child_declaration, child_fallback)
            elif isinstance(children, list):
                for index, child in enumerate(children):
                    if isinstance(child, ast.AST):
                        yield from visit(child, f"{key}/{field}/{index}", enclosing, child_declaration, child_fallback)

    yield from visit(ast.parse(text, filename=path), "", "", False)


def _yaml(text, path):
    loader = yaml.SafeLoader(text)

    def entries(node, inherited):
        if id(node) in inherited:
            raise ValueError(f"{path}:{node.start_mark.line + 1}: recursive YAML merge")
        inherited = inherited | {id(node)}
        merged, explicit = {}, {}
        for label, value in node.value:
            if label.tag == "tag:yaml.org,2002:merge":
                parents = reversed(value.value) if isinstance(value, yaml.SequenceNode) else (value,)
                for parent in parents:
                    if not isinstance(parent, yaml.MappingNode):
                        raise ValueError(f"{path}:{label.start_mark.line + 1}: YAML merge requires a mapping")
                    merged.update(entries(parent, inherited))
                continue
            name = loader.construct_object(label, deep=True)
            if name in explicit:
                raise ValueError(f"{path}:{label.start_mark.line + 1}: duplicate YAML key {name!r}")
            explicit[name] = label, value
        return merged | explicit

    def walk(node, key, context, parents):
        if id(node) in parents:
            raise ValueError(f"{path}:{node.start_mark.line + 1}: recursive YAML aliases")
        parents = parents | {id(node)}
        line = node.start_mark.line + 1
        if isinstance(node, yaml.MappingNode):
            for name, (label, value) in entries(node, set()).items():
                field = f"{key}/{_pointer(name)}"
                if _numeric(name):
                    yield Site(path, f"{field}/@key", label.start_mark.line + 1, repr(name), key)
                yield from walk(value, field, key, parents)
        elif isinstance(node, yaml.SequenceNode):
            for index, child in enumerate(node.value):
                yield from walk(child, f"{key}/{index}", key, parents)
        else:
            value = loader.construct_object(node, deep=True)
            if _numeric(value):
                yield Site(path, key, line, repr(value), context)

    try:
        index = 0
        while loader.check_node():
            root = loader.get_node()
            yield from walk(root, f"/document/{index}", "", set())
            index += 1
    finally:
        loader.dispose()


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


class _JsonNumber(str):
    """Keep the exact JSON numeric token separate from JSON strings."""


def reject_json_constant(token):
    raise ValueError(f"invalid JSON numeric constant {token}")


def _parsed_values(value, path, key=""):
    if isinstance(value, dict):
        for name, nested in value.items():
            field = f"{key}/{_pointer(name)}"
            if _numeric(name):
                yield Site(path, f"{field}/@key", 0, repr(name), key)
            yield from _parsed_values(nested, path, field)
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _parsed_values(nested, path, f"{key}/{index}")
    elif isinstance(value, _JsonNumber):
        yield Site(path, key, 0, str(value), key.rpartition("/")[0])
    elif _numeric(value):
        yield Site(path, key, 0, repr(value), key.rpartition("/")[0])


def _rows(text, path, suffix):
    delimiter = "," if suffix == ".csv" else "\t"
    for index, row in enumerate(csv.reader(io.StringIO(text), delimiter=delimiter, strict=True), start=1):
        for column, value in enumerate(row):
            if _numeric(value):
                yield Site(path, f"/row/{index}/field/{column}", index, value, repr(row))


def _hardware(text, path):
    for line, row in enumerate(text.splitlines(), start=1):
        for match in NUMERIC_TEXT.finditer(row):
            yield Site(path, f"/line/{line}/column/{match.start()}", line, match.group(), row)


def format_suffix(logical_path):
    name = Path(logical_path)
    if logical_path == FREEPDK45_CARD:
        return ".sp"
    return Path(name.stem).suffix if name.suffix == ".gz" else name.suffix


def supported(logical_path):
    return format_suffix(logical_path) in STRUCTURED | HARDWARE_TEXT | {".py"}


def scan(path: Path, logical_path: str):
    suffix = format_suffix(logical_path)
    if suffix not in STRUCTURED | HARDWARE_TEXT | {".py"}:
        raise ValueError(f"unsupported input format {suffix or '(no suffix)'}")
    if logical_path == FREEPDK45_CARD:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != FREEPDK45_CARD_SHA256:
            raise ValueError("FreePDK45 model card differs from its pinned upstream content")
        text = raw.decode("utf-8")
    else:
        compressed = Path(logical_path).suffix == ".gz"
        opener = gzip.open if compressed else open
        with opener(path, "rt", encoding="utf-8") as stream:
            text = stream.read()
    if suffix == ".py":
        yield from _python(text, logical_path)
    elif suffix in {".yaml", ".yml"}:
        yield from _yaml(text, logical_path)
    elif suffix == ".json":
        document = json.loads(text, object_pairs_hook=_json_pairs, parse_int=_JsonNumber,
                              parse_float=_JsonNumber, parse_constant=reject_json_constant)
        yield from _parsed_values(document, logical_path)
    elif suffix == ".toml":
        yield from _parsed_values(tomllib.loads(text), logical_path)
    elif suffix in {".csv", ".tsv"}:
        yield from _rows(text, logical_path, suffix)
    else:
        yield from _hardware(text, logical_path)


def _dump_python_site(node):
    from sys import version_info

    # Keep fingerprints stable when Python omits empty AST fields by default.
    if version_info >= (3, 13):
        return ast.dump(node, include_attributes=False, show_empty=True)
    return ast.dump(node, include_attributes=False)
