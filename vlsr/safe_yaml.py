"""YAML from outside the package, read without executing it, expanding it or running out of stack.

``yaml.SafeLoader`` never runs code, but it still lets a short document cost a lot or fail in unhandled ways: aliases can
expand to billions of values (each later walk of the data visits them all), nesting can exhaust the stack, a repeated
key silently wins, and a scalar such as ``2001-99-99`` or a 5,000-digit number raises a plain ``ValueError``. Every
loader here refuses those with a message that names the place.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple, Type

import yaml

# For files a user names or the package ships; the largest bundled one holds about 12,000 values, 12 levels deep. Text
# from a request has tighter limits (vlsr.ui_engine).
MAX_FILE_NODES = 2_000_000
MAX_DEPTH = 64
_MERGE = "tag:yaml.org,2002:merge"


class YamlLimitError(ValueError):
    """A document that expands to too many values, nests too deeply or refers to itself."""


class CheckedLoader(yaml.SafeLoader):
    """``SafeLoader`` whose unreadable scalars are YAML errors with a position."""

    def construct_object(self, node, deep=False):
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, TypeError, LookupError, AttributeError, OverflowError):
            tag = node.tag.rsplit(":", 1)[-1]
            shown = f"{node.value[:40]!r}" if isinstance(node, yaml.ScalarNode) else "this"
            raise yaml.constructor.ConstructorError(None, None, f"{shown} is not a valid {tag}",
                                                    node.start_mark) from None


class UniqueKeyLoader(CheckedLoader):
    """Refuses a repeated key: YAML readers disagree on which value wins."""

    REPEATED = "duplicate key {key!r}"

    def construct_mapping(self, node, deep=False):
        supplied = set()
        for key_node, _ in node.value:
            if key_node.tag == _MERGE:
                continue
            key = self.construct_object(key_node, deep=True)
            try:
                repeated = key in supplied
                supplied.add(key)
            except TypeError:
                raise yaml.constructor.ConstructorError("while reading a mapping", node.start_mark,
                                                        "mapping key must be scalar", key_node.start_mark) from None
            if repeated:
                raise yaml.constructor.ConstructorError("while reading a mapping", node.start_mark,
                                                        self.REPEATED.format(key=key), key_node.start_mark)
        return super().construct_mapping(node, deep=deep)


def check_nodes(root: yaml.Node, max_nodes: int = MAX_FILE_NODES, max_depth: int = MAX_DEPTH) -> None:
    """Refuse a document whose aliases expand past the node limit, recurse, or nest too deeply, before building it."""
    measured: Dict[int, Tuple[int, int]] = {}       # node -> (values, levels) once its aliases are expanded

    def measure(node: yaml.Node, depth: int) -> Tuple[int, int]:
        if id(node) in measured:
            return measured[id(node)]
        children = ([part for pair in node.value for part in pair] if isinstance(node, yaml.MappingNode)
                    else node.value if isinstance(node, yaml.SequenceNode) else ())
        values, levels = 1, 1
        for child in children if depth < max_depth else ():
            child_values, child_levels = measure(child, depth + 1)
            values, levels = values + child_values, max(levels, child_levels + 1)
        if values > max_nodes:
            raise YamlLimitError(f"the YAML expands to more than {max_nodes:,} values")
        if levels > max_depth or (children and depth >= max_depth):     # a self-reference ends up here too
            raise YamlLimitError(f"the YAML is nested more than {max_depth} levels deep or refers to itself")
        measured[id(node)] = values, levels
        return values, levels

    measure(root, 1)


def load(text: str, loader_class: Type[yaml.SafeLoader] = UniqueKeyLoader, *, max_nodes: int = MAX_FILE_NODES,
         max_depth: int = MAX_DEPTH) -> Any:
    """The one document in ``text``; raises ``yaml.YAMLError`` or ``YamlLimitError``."""
    try:
        loader = loader_class(text)     # reads ahead, so an unreadable character is refused here
        try:
            node = loader.get_single_node()
            if node is None:
                return None
            check_nodes(node, max_nodes, max_depth)
            return loader.construct_document(node)
        finally:
            loader.dispose()
    except RecursionError:
        raise YamlLimitError("the YAML is nested too deeply") from None
