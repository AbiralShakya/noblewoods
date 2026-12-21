"""One-sided branch tracing for service priced in a single reciprocal rate."""

from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import ceil, floor, frexp, fsum, inf, isfinite, ldexp, nextafter, sqrt, ulp
from operator import add, eq, ge, gt, le, lt, mul, ne, sub, truediv
from threading import Lock


_active = ContextVar("marginal_trace", default=None)


@dataclass
class Trace:
    origin: float
    side: int
    distance: float = inf
    events: set = field(default_factory=set)
    unsupported: set = field(default_factory=set)
    uncertain_interval: tuple[float, float] | None = None
    reverse_distance: float = inf
    reverse_events: set = field(default_factory=set)
    side_sensitive: bool = False
    unrepresentable: set = field(default_factory=set)
    _token: object = field(init=False, repr=False)

    def __enter__(self):
        self._token = _active.set(self)
        return self

    def __exit__(self, *_):
        _active.reset(self._token)

    def crossing(self, offset, label):
        distance = self.side * offset
        if not isfinite(distance) or not distance:
            return
        if distance < 0:
            if self.origin + offset == self.origin:
                self.side_sensitive = True
            elif -distance <= self.reverse_distance:
                if -distance < self.reverse_distance:
                    self.reverse_events.clear()
                    self.reverse_distance = -distance
                self.reverse_events.add(label)
            return
        if self.origin + offset == self.origin:
            self.unrepresentable.add(label)
            self.unsupported.add("comparison crossing is closer than a representable reciprocal-rate step")
            return
        if distance < self.distance:
            self.distance = distance
            self.events.clear()
            self.uncertain_interval = None
        if distance == self.distance:
            self.events.add(label)

    def conditioned_crossing(self, offset, uncertainty, label):
        """Stop before a crossing whose location is ill-conditioned in binary64."""
        scale = max(abs(self.origin), abs(self.origin + offset))
        if uncertainty <= sqrt(ulp(1.0)) * scale:
            self.crossing(offset, label)
            return
        distance = self.side * offset
        if distance <= 0:
            self.side_sensitive = True
            return
        lower = distance - uncertainty
        upper = distance + uncertainty
        nearest = self.origin + self.side * max(0, lower)
        farthest = self.origin + self.side * upper
        if lower <= 0 or nearest == self.origin:
            self.unsupported.add("comparison crossing lies in a binary64 uncertainty interval at the base")
            self.uncertain_interval = nearest, farthest
            return
        if lower <= self.distance:
            self.crossing(self.side * lower, "roundoff-sensitive comparison")
            self.uncertain_interval = nearest, farthest

    def include(self, part):
        self.unsupported.update(part.unsupported)
        self.side_sensitive |= part.side_sensitive
        self.unrepresentable.update(part.unrepresentable)
        if part.reverse_distance <= self.reverse_distance:
            if part.reverse_distance < self.reverse_distance:
                self.reverse_events.clear()
                self.reverse_distance = part.reverse_distance
            self.reverse_events.update(part.reverse_events)
        if part.distance <= self.distance:
            if part.distance < self.distance:
                self.distance = part.distance
                self.events.clear()
                self.uncertain_interval = None
            self.events.update(part.events)
            if part.uncertain_interval is not None:
                self.uncertain_interval = part.uncertain_interval

    def reverse(self):
        if self.side_sensitive or self.unsupported:
            return None
        return Trace(self.origin, -self.side, distance=self.reverse_distance, events=self.reverse_events.copy(),
                     reverse_distance=self.distance, reverse_events=self.events.copy())

    def variable(self, value, slope):
        return Number(value, slope)


# Hot paths ask these on every comparison and sum. Bind the context lookup
# directly so an untraced evaluation pays one C call, not a Python frame chain.
active_trace = _active.get


def tracing():
    return _active.get() is not None


def unsupported(reason):
    trace = _active.get()
    if trace is not None:
        trace.unsupported.add(reason)


class Number(float):
    """A float carrying (v + n*x) / (1 + d*x), with x measured from the current point.

    For homogeneous rate expressions the installed coefficient is also known.
    Keep it when re-anchoring so an unchanged service slope stays unchanged.
    """

    def __new__(cls, value, numerator=0.0, denominator=0.0, labels=frozenset(), opaque=False,
                *, rate=None, reciprocal=None):
        obj = float.__new__(cls, value)
        obj.numerator = numerator
        obj.denominator = denominator
        obj.labels = labels
        obj.opaque = opaque
        obj.rate = rate
        obj.reciprocal = reciprocal
        return obj

    @property
    def slope(self):
        return self.numerator - self.denominator * float(self)

    @property
    def constant(self):
        return not self.opaque and self.slope == 0

    def __deepcopy__(self, memo):
        return self

    def _binary(self, right, op):
        if type(right) in (float, int):
            return _scalar(self, float(right), op, reflected=False)
        if not isinstance(right, (int, float)):
            return NotImplemented
        return _operate(self, _number(right), op)

    def _reverse(self, left, op):
        if type(left) in (float, int):
            return _scalar(self, float(left), op, reflected=True)
        if not isinstance(left, (int, float)):
            return NotImplemented
        return _operate(_number(left), self, op)

    def __add__(self, other): return self._binary(other, add)
    def __radd__(self, other): return self._reverse(other, add)
    def __sub__(self, other): return self._binary(other, sub)
    def __rsub__(self, other): return self._reverse(other, sub)
    def __mul__(self, other): return self._binary(other, mul)
    def __rmul__(self, other): return self._reverse(other, mul)
    def __truediv__(self, other): return self._binary(other, truediv)
    def __rtruediv__(self, other): return self._reverse(other, truediv)
    def __neg__(self): return self * -1.0
    def __pos__(self): return self
    def __abs__(self): return -self if self < 0 else self
    def __bool__(self): return self != 0
    def __lt__(self, other): return _compare(self, other, lt)
    def __le__(self, other): return _compare(self, other, le)
    def __gt__(self, other): return _compare(self, other, gt)
    def __ge__(self, other): return _compare(self, other, ge)
    def __eq__(self, other): return _compare(self, other, eq)
    def __ne__(self, other): return _compare(self, other, ne)
    __hash__ = float.__hash__

    def __pow__(self, exponent):
        value = float(self) ** exponent
        return Number(value, labels=self.labels, opaque=not self.constant)

    def __ceil__(self):
        return _integer(self, ceil)

    def __floor__(self):
        return _integer(self, floor)

    def __int__(self):
        return floor(self) if self >= 0 else ceil(self)

    def __format__(self, spec):
        return format(float(self), spec)


def exact_key(value):
    """A hashable key equal only for inputs that price identically.

    Traced numbers compare by value alone, so the key also carries their
    slopes, labels and installed rates. Floats keep their sign through repr.
    Unsupported values raise TypeError and callers then skip memoization.
    """
    # Exact builtin types first: these branches return exactly what the
    # isinstance chain below returns for them, without walking it.
    kind = type(value)
    if kind is float:
        return (float, repr(value))
    if kind is str or kind is int or kind is bool or value is None:
        return (kind, value)
    if isinstance(value, Number):
        return (Number, repr(float(value)), exact_key(value.numerator), exact_key(value.denominator),
                frozenset(value.labels), value.opaque, exact_key(value.rate), exact_key(value.reciprocal))
    if isinstance(value, tuple):
        if len(value) < _LONG_TUPLE or _active.get() is not None:
            return (kind, tuple(map(exact_key, value)))
        return _long_tuple_key(value)
    if value is None or isinstance(value, (bool, int, str)):
        return (type(value), value)
    if isinstance(value, float):
        return (float, repr(value))
    if isinstance(value, frozenset):
        return (frozenset, frozenset(exact_key(item) for item in value))
    raise TypeError(f"no exact key for {type(value).__name__}")


# Long tuples, such as addressed DRAM extent ledgers, are keyed again on every
# repriced candidate and clock point. A key accepts only tuples, frozensets, plain
# scalars and Numbers, whose fields are fixed at construction, so one tuple object
# always has one key. Each entry holds its tuple, so an identity is never reused
# while the entry lives. Traced pricing keys every value afresh.
_LONG_TUPLE = 64
_LONG_TUPLE_KEYS = 1024
_long_tuple_keys: "OrderedDict[int, tuple]" = OrderedDict()
_long_tuple_lock = Lock()


def _long_tuple_key(value):
    with _long_tuple_lock:
        known = _long_tuple_keys.get(id(value))
        if known is not None and known[0] is value:
            _long_tuple_keys.move_to_end(id(value))
            return known[1]
    key = (type(value), tuple(map(exact_key, value)))
    with _long_tuple_lock:
        _long_tuple_keys[id(value)] = (value, key)
        _long_tuple_keys.move_to_end(id(value))
        while len(_long_tuple_keys) > _LONG_TUPLE_KEYS:
            _long_tuple_keys.popitem(last=False)
    return key


def _number(value):
    return value if isinstance(value, Number) else Number(value)


def _scalar(number, scalar, op, *, reflected):
    """Apply a plain scalar without allocating a second traced operand."""
    a = float(number)
    value = op(scalar, a) if reflected else op(a, scalar)
    labels = number.labels
    if number.opaque or number.constant:
        return Number(value, labels=labels, opaque=number.opaque)
    p, d = number.numerator, number.denominator
    rate, reciprocal = number.rate, number.reciprocal
    if op in (add, sub):
        numerator = op(scalar * d, p) if reflected else op(p, scalar * d)
        return Number(value, numerator, d, labels)
    if op is mul:
        return Number(value, scalar * p, d, labels, rate=scalar * rate if rate is not None else None,
                      reciprocal=scalar * reciprocal if reciprocal is not None else None)
    if not reflected:
        return Number(value, p / scalar, d, labels, rate=rate / scalar if rate is not None else None,
                      reciprocal=reciprocal / scalar if reciprocal is not None else None)
    if rate is not None:
        reciprocal = scalar / rate
        return Number(value, reciprocal, labels=labels, reciprocal=reciprocal)
    return Number(value, value * d, p / a, labels,
                  rate=scalar / reciprocal if reciprocal is not None else None)


def _operate(left, right, op):
    a, b = float(left), float(right)
    value = op(a, b)
    labels = left.labels | right.labels
    if left.opaque or right.opaque:
        return Number(value, labels=labels, opaque=True)
    p, q = left.numerator, right.numerator
    d, e = left.denominator, right.denominator
    left_constant, right_constant = left.constant, right.constant
    if left_constant and right_constant:
        return Number(value, labels=labels)
    rate, reciprocal = None, None
    if op in (add, sub):
        if left.rate is not None and right.rate is not None:
            rate = op(left.rate, right.rate)
        if left.reciprocal is not None and right.reciprocal is not None:
            reciprocal = op(left.reciprocal, right.reciprocal)
        if left_constant:
            numerator, denom = op(a * e, q), e
        elif right_constant:
            numerator, denom = op(p, b * d), d
        elif d == e:
            numerator, denom = op(p, q), d
        else:
            return Number(value, labels=labels, opaque=True)
    elif op is mul:
        if left_constant:
            numerator, denom = a * q, e
            rate = a * right.rate if right.rate is not None else None
            reciprocal = a * right.reciprocal if right.reciprocal is not None else None
        elif right_constant:
            numerator, denom = b * p, d
            rate = b * left.rate if left.rate is not None else None
            reciprocal = b * left.reciprocal if left.reciprocal is not None else None
        elif (left.rate is not None and right.reciprocal is not None
              or right.rate is not None and left.reciprocal is not None
              or d and not p and not e and q == b * d
              or e and not q and not d and p == a * e):
            return Number(value, labels=labels)
        else:
            return Number(value, labels=labels, opaque=True)
    else:
        if right_constant:
            numerator, denom = p / b, d
            rate = left.rate / b if left.rate is not None else None
            reciprocal = left.reciprocal / b if left.reciprocal is not None else None
        elif left_constant:
            # When the divisor is B/x, the coefficient of x is a/B at
            # every anchor. Dividing at the anchor and multiplying by 1/x
            # introduces rounding noise into an otherwise fixed slope.
            if right.rate is not None:
                reciprocal = a / right.rate
                numerator, denom = reciprocal, 0.0
            else:
                numerator, denom = value * e, q / b
                rate = a / right.reciprocal if right.reciprocal is not None else None
        elif d == e:
            numerator, denom = p / b, q / b
        else:
            return Number(value, labels=labels, opaque=True)
    return Number(value, numerator, denom, labels, rate=rate, reciprocal=reciprocal)


def _compare(left, right, op, label="comparison"):
    if not isinstance(right, (int, float)):
        return NotImplemented
    a, b = float(left), float(right)
    trace = _active.get()
    if trace is None or not isfinite(a) or not isfinite(b):
        return op(a, b)
    traced_right = isinstance(right, Number)
    if left.opaque or traced_right and right.opaque:
        unsupported("comparison involving a non-affine primitive")
        return op(a, b)
    p, q = left.slope, right.slope if traced_right else 0.0
    if not p and not q:
        return op(a, b)
    delta = a - b
    d, e = left.denominator, right.denominator if traced_right else 0.0
    linear = p - q + delta * (d + e)
    quadratic = p * e - q * d + delta * d * e
    # Policies and physics compare affine service or positive-rate rational bounds.
    # Denominators must preserve their signs on the interval.
    for coef in (d, e):
        if coef:
            trace.crossing(-1 / coef, "rate denominator")
    if d == e:
        linear = (p - q) + delta * d
        quadratic = 0
    if not p:
        linear, quadratic = delta * e - q, 0
    if not q:
        linear, quadratic = delta * d + p, 0
    if quadratic:
        # Solve for the roots of the cross-multiplied comparison. Use the
        # product of roots for the second root to avoid subtracting near equals.
        determinant = linear * linear - 4 * quadratic * delta
        if determinant >= 0:
            root = (-linear - (sqrt(determinant) if linear >= 0 else -sqrt(determinant))) / 2
            trace.crossing(root / quadratic, label)
            if root:
                trace.crossing(delta / root, label)
    elif linear and delta:
        # Cancellation in the value difference can make nearly parallel
        # branches' intersection poorly determined even when both slopes are
        # affine. Price a bracket instead of placing an exact knot there.
        trace.conditioned_crossing(-delta / linear, (ulp(a) + ulp(b)) / abs(linear), label)
    if not trace.side:
        return op(a, b)
    if not delta and linear:
        trace.side_sensitive = True
    return op(delta or linear * trace.side or quadratic, 0)


def _cross_value(number, target):
    trace = _active.get()
    if trace is None or number.constant:
        return
    divisor = number.numerator - target * number.denominator
    if divisor:
        trace.crossing((target - float(number)) / divisor, "integer rounding")


def _integer(number, operation):
    value = float(number)
    if number.opaque:
        unsupported("non-affine integer rounding")
        return operation(value)
    trace = _active.get()
    if trace is None or number.constant or not trace.side:
        return operation(value)
    sign = number.slope * trace.side
    attained = operation(value)
    if value == attained:
        trace.side_sensitive = True
        if sign > 0 and operation is ceil:
            attained += 1
        elif sign < 0 and operation is floor:
            attained -= 1
    target = attained if (sign > 0) == (operation is ceil) else attained + (1 if sign > 0 else -1)
    _cross_value(number, target)
    if not trace.side_sensitive:
        other = floor(value) if target > value else ceil(value)
        _cross_value(number, other)
    return attained


def ceil_beat(value):
    """Clock/packet rounding, including the evaluator's one-ULP convention."""
    if not isinstance(value, Number) or value.constant:
        return ceil(value - ulp(value))
    trace = _active.get()
    if trace is None or not trace.side:
        return ceil(float(value) - ulp(value))
    if value.opaque or value <= 0:
        unsupported("clock rounding outside positive affine service")
        return ceil(float(value) - ulp(value))
    raw = float(value)
    sign = value.slope * trace.side
    _, exponent = frexp(raw)
    lower = ldexp(0.5, exponent)
    upper = ldexp(1.0, exponent)
    # At a binade boundary the left limit has the smaller ulp.
    quantum = ulp(nextafter(raw, 0)) if sign < 0 and raw == lower else ulp(raw)
    if sign:
        if raw == lower:
            trace.side_sensitive = True
        _cross_value(value, upper)
        _cross_value(value, lower if raw != lower else lower / 2)
    rounded = value - quantum
    return ceil(rounded)


def labelled(value, label):
    """Attach a dependency to a timing term while tracing."""
    if not tracing() or not isinstance(value, (float, int)) or not isfinite(value) or float(value) == 0:
        return value
    n = _number(value)
    return Number(value, n.numerator, n.denominator, n.labels | {label}, n.opaque,
                  rate=n.rate, reciprocal=n.reciprocal)


class _LabelChain:
    """Share prefixes of long scheduled dependency paths."""

    __slots__ = ("left", "right", "flat")

    def __init__(self, left, right):
        self.left, self.right = left, right
        self.flat = None

    def __or__(self, other):
        return _LabelChain(self, other) if other and other is not self else self

    __ror__ = __or__

    def __iter__(self):
        if self.flat is None:
            pending, visited, labels = [self], set(), set()
            while pending:
                node = pending.pop()
                if not isinstance(node, _LabelChain):
                    labels.update(node)
                elif node not in visited:
                    visited.add(node)
                    if node.flat is None:
                        pending.extend((node.left, node.right))
                    else:
                        labels.update(node.flat)
            self.flat = frozenset(labels)
        return iter(self.flat)


def kernel_label(value, name):
    """Keep the physical dependencies grouped by the kernel that uses them."""
    if not tracing() or not isfinite(value) or float(value) == 0:
        return value
    kernel = f"kernel:{name}"
    n = _number(value)
    physical = frozenset(label for label in n.labels if isinstance(label, str)
                         and (label.startswith(("compute:", "memory:", "link:", "logic_ingress:", "dq:"))
                              or label == "interconnect"))
    return Number(n, n.numerator, n.denominator, _LabelChain(n.labels, {(kernel, physical)}), n.opaque,
                  rate=n.rate, reciprocal=n.reciprocal)


def preserve(value):
    """Coerce ordinary backend inputs to float while retaining traced rates."""
    return value if isinstance(value, Number) else float(value)


def affine(value):
    if isinstance(value, Number):
        if value.opaque or value.denominator:
            unsupported("objective is outside the affine service class")
            return None, value.labels
        return value.slope, value.labels
    return 0.0, frozenset()


def _continuous_compare(left, right, op):
    if isinstance(left, Number):
        return _compare(left, right, op, "continuous comparison")
    if isinstance(right, Number):
        return _compare(right, left, gt if op is lt else lt, "continuous comparison")
    return op(left, right)


def continuous_gt(left, right):
    return _continuous_compare(left, right, gt)


def _extreme(args, key, default, choose, compare):
    if not tracing() or key is not None:
        if not args:
            return choose()
        return choose(*args, key=key, **({"default": default} if default is not _MISSING else {}))
    entries = iter(args[0]) if len(args) == 1 else iter(args)
    winner = next(entries, _MISSING)
    if winner is _MISSING:
        return choose(()) if default is _MISSING else default
    for item in entries:
        if _continuous_compare(item, winner, compare):
            winner = item
        elif isinstance(item, Number) and isinstance(winner, Number) and (
                float(item) == float(winner) and item.numerator == winner.numerator
                and item.denominator == winner.denominator and not (item.opaque or winner.opaque)):
            winner = Number(winner, winner.numerator, winner.denominator, winner.labels | item.labels,
                            rate=winner.rate, reciprocal=winner.reciprocal)
    return winner


_MISSING = object()


def maximum(*args, key=None, default=_MISSING):
    # Untraced fast path; identical to _extreme's first branch.
    if key is not None or _active.get() is None:
        if default is _MISSING:
            return max(*args, key=key)
        return max(*args, key=key, default=default)
    return _extreme(args, key, default, max, gt)


def minimum(*args, key=None, default=_MISSING):
    if key is not None or _active.get() is None:
        if default is _MISSING:
            return min(*args, key=key)
        return min(*args, key=key, default=default)
    return _extreme(args, key, default, min, lt)


def total(values):
    """Retain the ordinary float sum as the value and trace its coefficient separately."""
    if not tracing():
        return sum(values)
    terms = tuple(values)
    traced = [term for term in terms if isinstance(term, Number)]
    if not traced:
        return sum(terms)
    value = sum(float(term) if isinstance(term, Number) else term for term in terms)
    if all(not term.denominator and not term.opaque for term in traced):
        return Number(value, sum(term.numerator for term in traced),
                      labels=frozenset().union(*(term.labels for term in traced)))
    result = sum(terms)
    numerator = result.numerator + result.denominator * (value - float(result))
    return Number(value, numerator, result.denominator, result.labels, result.opaque)


def accurate_total(values):
    """Use the evaluator's accurate sum for both service and its coefficients."""
    if not tracing():
        return fsum(values)
    terms = tuple(values)
    traced = [term for term in terms if isinstance(term, Number)]
    value = fsum(terms)
    if not traced:
        return value
    labels = frozenset().union(*(term.labels for term in traced))
    if any(term.denominator or term.opaque for term in traced):
        result = total(terms)
        return Number(value, result.numerator, result.denominator, labels, result.opaque)
    return Number(value, fsum(term.numerator for term in traced), labels=labels)
