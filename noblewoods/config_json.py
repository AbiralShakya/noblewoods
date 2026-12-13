"""Decode JSON configurations with unique object keys."""

import json


def load_json(text):
    def unique_keys(pairs):
        mapping = {}
        for key, value in pairs:
            if key in mapping:
                raise ValueError(f"duplicate key {key!r}")
            mapping[key] = value
        return mapping

    return json.loads(text, object_pairs_hook=unique_keys)
