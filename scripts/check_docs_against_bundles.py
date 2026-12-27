"""Which numbers in README.md and docs/ disagree with the bundle of the same case?

usage: python scripts/check_docs_against_bundles.py [FILE ...] [--all] [--json]      seconds; reads bundles/ and stored answers, runs nothing. Exit 1 when a number disagrees or drifted.
docs/predictions/ is left out: a prediction stays as it was written.

A number is judged when the text around it names one chip, one model, one number of users and one unit that a bundle holds: speed, energy a token, step time or power. Each is looked for in
the cell or sentence first, then the column, the row, the caption, the headings and the top of the page; the nearest place that names one decides, and a place that names two decides nothing.
It must match to the digits it is written with. Four ways out, each counted:

  other case    the words around it say the chip, the schedule or the engine was changed (CHANGED below), so no bundle speaks for it. Read these with --all
  far off       over 20% from the bundle (10% for a time or a power, which are often a part of the step): more likely another quantity than an old one. Read these with --all
  dated         the page or the section holds `<!-- bundles: dated, REASON -->`: a record of what an earlier engine gave, kept as it was. A dated page must also say so in its text
  not judged    numbers with a unit whose case the text does not fix; only counted

Before any of that, docs/number_sources.json says outright where a number comes from: a bundle, or a JSON file that a named script writes. Those are

  tied          the page says what the source says, to the digits it is written with
  DRIFTED       it does not, or the sentence was changed and the entry was not, or the source is gone. Exit 1, like DISAGREES

The entries: {"file": page, "text": the words, {} for each number, "is": [a source for each number]}, or {"file": page, "block": NAME, "is": [source]} for a table between `<!-- table:NAME -->`
and `<!-- end -->` that must equal the stored lines. A source is "FILE.json > key > key" or "bundle NAME > quantity"; {"how": "a/b", "of": [a, b]} is worked out from two of them, and "times" changes the unit.
"kind" says what sort of number it is: floor, analytical estimate, simulation, RTL, layout or measurement."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "bundles"
SOURCES = ROOT / "docs" / "number_sources.json"

CHIPS = (("nw45_vlsr_realistic_128", r"nw45_vlsr_realistic_128|128\s?[x×]\s?64(?! is)"), ("nw45_vlsr2", r"nw45_vlsr2|five\s+128\s?[x×]\s?64|second design"),
         ("nw45_vlsr_realistic", r"nw45_vlsr_realistic(?!_128)|64\s?[x×]\s?64(?<!128x64)|realistic chip|our 45 nm chip|45 nm chip of ours"))
MODELS = (("qwen4_35b_a3b", r"qwen4[-_ ]35b[-_]a3b"), ("qwen3_8b", r"qwen3[-_ ]8b"))
# words that make it another case than the bundle's
CHANGED = re.compile(r"\b(before|public|was|were|without|one sum|\d sums?|no wait|sums? (a|for each|per) block|counted\w*|instead|if |with (a|an|the|one|two|its|all|both)\b|analytic|half|twice|"
                     r"skewed|corner|tiles?|stored|older?|would|costs?|limit|ideal|most|gate|prefill|forward|backward|training|train_\w+|prompt|RTL|today|nw45_vlsr\b(?!_)|nw7\w*|A100|H100|B200|MI300X|"
                     r"full physics|HotSpot|7 nm|ASAP7|moves?|(?:tp|ep|pp|dp) \d+|\d+ chips|rank|tensor|expert parallel|rack|zeros|high_threshold|yours|your|swap|85 C|hot|draws|loop|streams?|TPU|wide|assist|standby|delta|saves?|less|more|faster|slower)\b", re.I)
SPEED, ENERGY, STEP, WATTS = "tokens_per_s", "j_per_token", "step_time_s", "power_w"
UNITS = ((SPEED, 1.0, r"tok/s|[Tt]okens/s|[Tt]okens a second|[Tt]okens per second"), (ENERGY, 1e3, r"mJ(?: a token| per token|/tok(?:en)?)?"), (ENERGY, 1.0, r"J a token|J/token|J per token"),
         (STEP, 1e3, r"ms(?: a step)?"), (WATTS, 1.0, r"W"))
NUMBER = r"(?<![\w.,/+-])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w%]|\.\d|,\d)"
USERS = re.compile(r"\b(\d+) users?\b|\bbatch[- ]?(?:size )?(\d+)|\b(?:decode|generating),? (\d+)\b|\b(one) user\b|\bB ?= ?(\d+)", re.I)
MARK = re.compile(r"<!--\s*bundles:\s*dated,\s*(.+?)\s*-->")


def held():
    """(chip, model, users) -> {quantity: value}, from every bundle of a decode step."""
    out, paired = {}, {}
    for path in sorted(FOLDER.glob("*/bundle.json")):
        b = json.loads(path.read_text(encoding="utf-8"))
        e = b["experiment"]
        if e["phase"] == "decode" and e["context"] == 4096:
            values = {q["quantity"]: q["value"] for q in b["quantities"]}
            out[e["chip"], e["model"], e["batch"]] = {**values, "bundle": b["name"]}
            for chip, field in ((e["chip"], "same_traffic_j_per_token"), (e["reference"], "reference_same_traffic_j_per_token")):       # what a chip takes depends on whom it waits for
                paired.setdefault((chip, e["model"], e["batch"]), []).append(b["energy"].get(field))
    for case, values in paired.items():
        if case in out:
            out[case]["same_traffic"] = [v for v in dict.fromkeys(values) if v is not None]
    return out


def names(text, table):
    """The one entry of a table a text names, None if none, or "several"."""
    found, rest = [], text
    for name, pattern in table:                         # longer names first, and taken out, so that _128 is not also the other
        if re.search(pattern, rest, re.I):
            found.append(name)
            rest = re.sub(pattern, " ", rest, flags=re.I)
    return None if not found else found[0] if len(found) == 1 else "several"


def users_in(text):
    found = {1 if m.group(4) else int(next(g for g in m.groups() if g)) for m in USERS.finditer(text)}
    return None if not found else found.pop() if len(found) == 1 else "several"


def nearest(places, read):
    for text in places:
        if text and (found := read(text)) is not None:
            return found if found != "several" else None
    return None


def cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def quotes(path):
    """Every number with a unit: line, number as written, quantity, scale, the places around it nearest first, dated or not."""
    lines = path.read_text(encoding="utf-8").splitlines()
    page_reason = next((m.group(1) for line in lines[:12] if (m := MARK.search(line))), None)
    top = " ".join(line for line in lines[:12] if not line.startswith("|") and not MARK.search(line))
    headings, caption, reason, i, code = {}, "", page_reason, 0, False
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            code = not code
        elif not code and (h := re.match(r"(#+) (.*)", line)):
            headings = {k: v for k, v in headings.items() if k < len(h.group(1))} | {len(h.group(1)): h.group(2)}
            caption, reason = "", page_reason
        elif m := MARK.search(line):
            reason = m.group(1)
        elif not code and line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"\s*\|[\s:|-]+\|?\s*$", lines[i + 1]):
            head, i, carried, going_on = cells(line), i + 2, {}, ""
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                row = cells(lines[i])
                labels = []
                for j, cell in enumerate(row[:3]):          # an empty label repeats the one above
                    if not cell and j in carried:
                        cell = carried[j]
                    if not re.fullmatch(r"[*\s]*[+-]?[\d.,]+[*\s%]*(\([\d.,]+\))?", cell) or re.fullmatch(r"users?|batch", head[j] if j < len(head) else "", re.I):
                        carried[j] = cell
                        labels.append(f"{cell} users" if re.fullmatch(r"users?|batch", head[j] if j < len(head) else "", re.I) and re.match(r"\d+$", cell) else
                                      re.sub(r"^(\d+)(?=, )", r"\1 users", cell) if re.match(r"users?$", head[j] if j < len(head) else "", re.I) else cell)
                if (stated := re.match(r"\d+, (.+)", row[0])):            # "1, tok/s" over "16" and "64": the unit goes on
                    going_on = stated.group(1)
                elif going_on and re.fullmatch(r"\d+", row[0]):
                    labels.append(going_on)
                first = " ".join(labels)
                for j, cell in enumerate(row):
                    column = head[j] if j < len(head) else ""
                    for k, n in enumerate(re.finditer(NUMBER, cell)):
                        after = cell[n.end():]
                        unit = next(((q, s) for q, s, p in UNITS if re.match(rf"\s*(?:{p})(?![\w/])", after)), None)
                        if unit is None:                    # the unit may stand in the column or the row's label
                            unit = next(((q, s) for where in (column, first, re.split(r"(?<=[.:]) ", caption)[-1]) for q, s, p in UNITS if re.search(rf"(?<![\w/])(?:{p})(?![\w/])", where)), None)
                            if ";" in cell and k < 2:           # speed; energy
                                unit = ((SPEED, 1.0), (ENERGY, 1e3))[k] if unit else None
                            elif unit and "(" in cell[:n.start()]:
                                unit = (ENERGY, 1e3) if unit[0] == SPEED and re.search(r"\(mJ|mJ a token\)", f"{column} {caption}") else None
                        if unit and not (column in head[:1] and column.lower() in ("users", "batch")):
                            yield i + 1, n.group(0), *unit, [cell, column, first, caption, *[headings[k] for k in sorted(headings, reverse=True)], top], f"{cell} {column} {first}", caption, reason
                i += 1
            continue
        elif line.strip():
            for sentence in [line] if code else re.split(r"(?<=[.;:])\s+(?=[A-Z`*])", line):
                for q, s, p in UNITS:
                    for n in re.finditer(NUMBER + rf"\s*(?:{p})(?![\w/])", sentence):
                        yield i + 1, n.group(1) + (n.group(2) or ""), q, s, [sentence, line, *[headings[k] for k in sorted(headings, reverse=True)], top], sentence, "", reason
            caption = caption if code or line.startswith("<!--") else line          # a marker is no caption: the line above it is
        i += 1


WRITTEN = r"([+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
HOW = {"a/b": lambda a, b: a / b, "a/b-1": lambda a, b: a / b - 1, "1-a/b": lambda a, b: 1 - a / b, "a-b": lambda a, b: a - b, "a*b": lambda a, b: a * b}


def looked_up(source, root, cache):
    """The value a source names. KeyError, IndexError or OSError where it is not there."""
    if isinstance(source, dict):
        values = [looked_up(v, root, cache) for v in source["of"]]
        return (HOW[source["how"]](*values) if "how" in source else values[0]) * source.get("times", 1)
    where, *keys = source.split(" > ")
    name = f"bundles/{where[7:]}/bundle.json" if where.startswith("bundle ") else where
    if name not in cache:
        cache[name] = json.loads((root / name).read_text(encoding="utf-8"))
    value = cache[name]
    if where.startswith("bundle ") and len(keys) == 1:
        return next((q["value"] for q in value["quantities"] if q["quantity"] == keys[0]), None) or value["energy"][keys[0]]
    for key in keys:
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def tied(path, rules, root=ROOT, cache=None):
    """What docs/number_sources.json says of one page: a row for each number it names, "tied" or "DRIFTED"."""
    text, cache = path.read_text(encoding="utf-8"), {} if cache is None else cache
    name = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    for rule in (r for r in rules if r["file"] == name):
        label = rule.get("text") or f"table:{rule['block']}"
        row = {"file": name, "line": 0, "shown": label, "quantity": "stated source", "verdict": "DRIFTED"}
        if "block" in rule:
            found = re.search(rf"<!-- table:{re.escape(rule['block'])} -->\n(.*?)\n<!-- end -->", text, re.S)
        else:
            every = list(re.finditer(WRITTEN.join(re.escape(part) for part in rule["text"].split("{}")), text))
            if len(every) > 1:
                yield {**row, "why": f"these words stand {len(every)} times on the page; name more of them"}
                continue
            found = every[0] if every else None
        if not found:
            yield {**row, "why": "the page no longer says this; change its entry in docs/number_sources.json too"}
            continue
        row["line"] = first = text.count("\n", 0, found.start(1)) + 1
        try:
            values = [looked_up(source, root, cache) for source in rule["is"]]
        except (KeyError, IndexError, OSError, TypeError, ValueError) as error:
            yield {**row, "why": f"its source is not there: {error!r}"}
            continue
        if "block" in rule:
            here, stored = found.group(1).strip().splitlines(), "\n".join(values[0]).strip().splitlines()
            first += found.group(1)[:len(found.group(1)) - len(found.group(1).lstrip())].count("\n")
            for i, (a, b) in enumerate(zip(here, stored)):
                if a != b:
                    yield {**row, "line": first + i, "shown": a, "why": f"the source says {b}"}
                else:
                    for n in re.finditer(NUMBER, a):
                        yield {**row, "line": first + i, "shown": n.group(0), "verdict": "tied"}
            if len(here) != len(stored):
                yield {**row, "why": f"{len(here)} lines on the page, {len(stored)} in the source"}
            continue
        if len(values) != len(found.groups()):
            yield {**row, "why": f"{len(found.groups())} numbers and {len(values)} sources"}
            continue
        for k, (shown, value) in enumerate(zip(found.groups(), values), 1):
            digits, plain = len(shown.partition(".")[2]), float(shown.replace(",", "").replace("\u2212", "-"))
            here = {**row, "line": text.count("\n", 0, found.start(k)) + 1, "shown": shown.lstrip("+-\u2212")}
            if isinstance(value, (int, float)) and abs(plain - value) <= 0.5000001 * 10 ** -digits:
                yield {**here, "verdict": "tied"}
            else:
                yield {**here, "why": f"the source says {value:,.{digits + 1}f}" if isinstance(value, (int, float)) else f"the source holds {value!r:.80}"}


def judge(path, bundles, stated=()):
    """Every number with a unit, once. What a stated source covers is not judged again by the words around it."""
    left = {}
    for row in stated:
        left.setdefault((row["line"], row["shown"]), []).append(row["verdict"])
    for row in by_words(path, bundles):
        held = left.get((row["line"], row["shown"]))
        yield {**row, "verdict": held.pop(0)} if held else row


def by_words(path, bundles):
    for line, shown, quantity, scale, places, close, caption, reason in quotes(path):
        case = nearest(places, lambda t: names(t, CHIPS)), nearest(places, lambda t: names(t, MODELS)), nearest(places, users_in)
        row = {"file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path), "line": line, "shown": shown, "quantity": quantity, "case": case}
        if case not in bundles:
            yield {**row, "verdict": "not judged"}
            continue
        if quantity == ENERGY and re.search(r"same traffic", close, re.I):
            quantity = "same_traffic"
        value = bundles[case].get(quantity)
        if not value:
            yield {**row, "verdict": "not judged"}
            continue
        digits, written = len(shown.partition(".")[2]), float(shown.replace(",", ""))
        value = min((v * scale for v in (value if isinstance(value, list) else [value])), key=lambda v: abs(v - written))
        row.update(bundle=bundles[case]["bundle"], bundle_says=f"{value:,.{max(digits, 1 if value < 1000 else 0)}f}", off=written / value - 1)
        if abs(written - value) <= 0.5000001 * 10 ** -digits:
            yield {**row, "verdict": "agrees"}
        elif abs(written / value - 1) > (0.2 if quantity in (SPEED, ENERGY, "same_traffic") else 0.1):
            yield {**row, "verdict": "far off"}
        elif reason:
            yield {**row, "verdict": "dated", "reason": reason}
        elif CHANGED.search(close) or CHANGED.search(caption):
            yield {**row, "verdict": "other case"}
        else:
            yield {**row, "verdict": "DISAGREES"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*")
    p.add_argument("--all", action="store_true", help="also list the numbers of other cases and dated pages")
    p.add_argument("--json", action="store_true")
    p.add_argument("--share", action="store_true", help="for each page, how many of its numbers with a unit have a source")
    a = p.parse_args(argv)
    bundles = held()
    if not bundles:
        sys.exit("no bundles: python repro/claim_bundles.py makes them")
    files = [Path(f).resolve() for f in a.files] or [ROOT / "README.md", ROOT / "USER_GUIDE.md", *(f for f in sorted((ROOT / "docs").rglob("*.md")) if f.parent.name != "predictions")]
    rules, cache, found, drifted, unitless = json.loads(SOURCES.read_text(encoding="utf-8")) if SOURCES.exists() else [], {}, [], [], 0
    for path in files:
        stated = list(tied(path, rules, ROOT, cache))
        rows = list(judge(path, bundles, stated))
        drifted += [row for row in stated if row["verdict"] == "DRIFTED"]
        unitless += max(0, sum(row["verdict"] == "tied" for row in stated) - sum(row["verdict"] == "tied" for row in rows))
        found += rows
    gone = {r["file"] for r in rules if not (ROOT / r["file"]).exists()}
    if a.json:
        print(json.dumps(found + drifted, indent=1))
    else:
        for row in found:
            if row["verdict"] == "DISAGREES" or a.all and row["verdict"] in ("other case", "far off", "dated"):
                print(f"{row['file']}:{row['line']}: {row['shown']} ({row['quantity']}), {row['bundle']} says {row['bundle_says']}, {row['off']:+.1%}" + ("" if row["verdict"] == "DISAGREES" else f"  [{row['verdict']}]"))
        for row in drifted:
            print(f"{row['file']}:{row['line']}: DRIFTED: {row['shown']}: {row['why']}")
        for name in sorted(gone):
            print(f"{name}: DRIFTED: docs/number_sources.json names a page that is not there")
        if a.share:
            for path in files:
                rows = [row for row in found if row["file"] == (path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path))]
                sure = sum(row["verdict"] in ("agrees", "tied") for row in rows)
                print(f"{rows[0]['file'] if rows else path.name}: {sure} of {len(rows)}")
        count = {}
        for row in found:
            count[row["verdict"]] = count.get(row["verdict"], 0) + 1
        sure = count.get("agrees", 0) + count.get("tied", 0)
        print(f"{len(bundles)} bundles, {len(files)} pages, {len(found)} numbers with a unit: " + ", ".join(f"{n} {v}" for v, n in sorted(count.items(), key=lambda kv: -kv[1])))
        print(f"With a source: {sure} of {len(found)} ({sure / max(1, len(found)):.1%}), and {unitless} more that carry no unit, such as a ratio.")
    return int(bool(drifted or gone) or any(row["verdict"] == "DISAGREES" for row in found))


if __name__ == "__main__":
    sys.exit(main())
