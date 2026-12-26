"""The workbench's Circuits tab: one chip file followed from a wire to a rack, each step drawn from engine numbers.

``install(app)`` adds four routes to the workbench. ``vlsr/stack/steps/<id>.py`` holds one step's fixed data (circuit
tables, link budgets, channel files) behind ``data()``; ``vlsr/stack/point.py`` is the one engine run every step shares.
The matching drawing is ``ui/src/stack/views/<id>.ts``. Nothing here changes an engine result.
"""

import asyncio
import hashlib
import importlib
import json
import math
import os
import pkgutil
import re
import subprocess
import sys
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from vlsr._resources import resource_path

MAX_SPEC = 100_000
TIMEOUT_S = 240
PREFILL_TIMEOUT_S = 1800         # the first prompt of a model on a chip is counted tile by tile, and on few cores that takes minutes
FIRST_SPEC = ("examples", "chips", "nw45_vlsr_realistic.yaml")


def finite(x):
    """JSON has no infinity: null says there is no number."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def step_names() -> List[str]:
    from vlsr.stack import steps
    return sorted(m.name for m in pkgutil.iter_modules(steps.__path__) if not m.name.startswith("_"))


def opening_spec() -> str:
    """The chip file the tab opens on, without its heading comment."""
    return re.sub(r"\A(#.*\n)+", "", resource_path(*FIRST_SPEC).read_text())


_fixed: Dict[str, Any] = {}


def fixed_data() -> Dict[str, Any]:
    """Every step's own data, read once. A step whose data cannot be read says why, and the others still work."""
    if not _fixed:
        from vlsr.accuracy import corrected
        out: Dict[str, Any] = {"spec": opening_spec(), "steps": {},
                               "corrected": {"45": corrected(45), "7": corrected(7), "other": corrected(None)}}
        for name in step_names():
            try:
                out["steps"][name] = importlib.import_module(f"vlsr.stack.steps.{name}").data()
            except Exception as error:
                out["steps"][name] = {"error": f"{type(error).__name__}: {error}"[:400]}
        _fixed.update(finite(out))
    return _fixed


class Runner:
    """Engine runs in processes of their own: a run holds its process for seconds, and a newer edit stops an older run."""

    def __init__(self):
        self.lock, self.live, self.kept = threading.Lock(), {}, OrderedDict()

    def stop(self) -> None:
        with self.lock:
            for child in self.live.values():
                child.kill()

    def run(self, request: Dict[str, Any], viewer: str, program: str = "vlsr.stack.point") -> Dict[str, Any]:
        key = hashlib.sha256(json.dumps([program, request], sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.kept:
                self.kept.move_to_end(key)
                return self.kept[key]
            old = self.live.pop(viewer, None)
            if old:
                old.kill()
            from vlsr.stack import answers
            found = answers.find(request) if program == "vlsr.stack.point" else None
            if found is not None:
                self.kept[key] = found
                return found
            child = subprocess.Popen([sys.executable, "-m", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
            self.live[viewer] = child
        try:
            limit = PREFILL_TIMEOUT_S if request.get("phase") == "prefill" else TIMEOUT_S
            out, err = child.communicate(json.dumps(request), timeout=limit)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            return {"ok": False, "reason": f"The engine took longer than {limit} seconds on this chip."}
        finally:
            with self.lock:
                if self.live.get(viewer) is child:
                    del self.live[viewer]
        if child.returncode and child.returncode < 0:
            return {"superseded": True}
        try:
            answer = json.loads(out.strip().splitlines()[-1])
        except (IndexError, ValueError):
            return {"ok": False, "reason": (err.strip().splitlines() or ["the engine stopped without an answer"])[-1][:600]}
        with self.lock:
            self.kept[key] = answer
            while len(self.kept) > 60:
                self.kept.popitem(last=False)
        return answer


def install(app, *, hosted: bool = False) -> None:
    from fastapi import HTTPException
    from pydantic import BaseModel, Field

    runner = Runner()
    app.state.stack_runner = runner

    class PointRequest(BaseModel):
        spec: str = Field(max_length=MAX_SPEC)
        model: str = Field(max_length=200)
        phase: str = "decode"
        batch: int = Field(ge=1, le=256)
        context: int = Field(ge=64, le=131072)
        viewer: str = Field("one", max_length=60)
        # Optional, and absent from the engine's request unless set (docs/design/architecture_view.md).
        architecture: bool = False
        formats: Optional[str] = Field(None, pattern="^(released|native)$")
        chip: Optional[str] = Field(None, max_length=80, pattern="^[A-Za-z0-9_]+$")
        optimizer: Optional[str] = Field(None, pattern="^(adamw|muon|sgdm|lion)$")
        recompute: Optional[str] = Field(None, pattern="^layers$")
        train_format: Optional[str] = Field(None, pattern="^(megatron|precision-aware|precision-aware-bf16|adamw-8bit)$")
        train_table: Optional[str] = Field(None, pattern="^(rows|host)$")
        lookup: Optional[str] = Field(None, pattern="^(host|nvme)$")
        host_link: Optional[Dict[str, float]] = None

    class RackRequest(PointRequest):
        chips: int = Field(ge=1, le=4096)
        strategy: str = "tp"
        topology: str = "nvl72"
        algorithm: str = "ring"
        group: Optional[int] = Field(None, ge=1, le=4096)
        stages: Optional[int] = Field(None, ge=1, le=512)

    def ask(req, extra: Optional[Dict[str, Any]] = None):
        if hosted:
            raise HTTPException(403, "This tab runs the engine on chip files you write, so it works only on your own machine.")
        body = {"spec": req.spec, "model": req.model, "phase": req.phase, "batch": req.batch, "context": req.context, **(extra or {}),
                **{k: v for k in ("architecture", "formats", "chip", "optimizer", "recompute", "train_format", "train_table", "lookup", "host_link", "group", "stages") if (v := getattr(req, k, None))}}
        return runner.run(body, f"{'rack' if extra else 'point'}:{req.viewer}")

    @app.get("/api/stack")
    async def stack():
        return await asyncio.to_thread(fixed_data)

    @app.post("/api/stack/point")
    async def point(req: PointRequest):
        return await asyncio.to_thread(ask, req)

    class CircuitRequest(BaseModel):
        spec: str = Field(max_length=MAX_SPEC)
        model: str = Field(max_length=200)
        phase: str = "decode"
        batch: int = Field(ge=1, le=256)
        context: int = Field(ge=64, le=131072)
        viewer: str = Field("one", max_length=60)
        block: str = Field(pattern="^(mac:bf16|mac:int8|sram|lane|bus|hbm_phy)$")
        energy: float = Field(1.0, ge=0, le=100)            # times ours
        period: Optional[float] = Field(None, gt=0, le=100)

    @app.post("/api/stack/circuit")
    async def circuit(req: CircuitRequest):
        if hosted:
            raise HTTPException(403, "This tab runs the engine on chip files you write, so it works only on your own machine.")
        body = req.model_dump(exclude={"viewer"}, exclude_none=True)
        return await asyncio.to_thread(runner.run, body, f"circuit:{req.viewer}", "vlsr.stack.circuit")

    class FollowRequest(BaseModel):
        spec: str = Field(max_length=MAX_SPEC)
        chip: Optional[str] = Field(None, max_length=80, pattern="^[A-Za-z0-9_]*$")      # a preset in place of ``spec``
        model: str = Field(max_length=200)
        step: str = Field("forward", pattern="^(generating|prompt|forward|backward|training)$")
        batch: Optional[int] = Field(None, ge=1, le=256)
        context: int = Field(4096, ge=64, le=131072)
        what: str = Field(max_length=60)
        faster: float = Field(1.2, gt=1, le=1000)
        energy: Optional[float] = Field(None, ge=0, le=100)
        period: Optional[float] = Field(None, gt=0, le=100)
        chips: List[int] = Field([8, 32, 576], min_length=1, max_length=6)
        splits: List[str] = Field(["tp", "dp"], min_length=1, max_length=4)
        viewer: str = Field("one", max_length=60)

    @app.post("/api/stack/follow")
    async def follow(req: FollowRequest):
        if hosted:
            raise HTTPException(403, "This tab runs the engine on chip files you write, so it works only on your own machine.")
        return await asyncio.to_thread(runner.run, req.model_dump(exclude={"viewer"}, exclude_none=True), f"follow:{req.viewer}", "vlsr.stack.follow")

    @app.post("/api/stack/rack")
    async def rack(req: RackRequest):
        return await asyncio.to_thread(ask, req, {"chips": req.chips, "strategy": req.strategy, "topology": req.topology, "algorithm": req.algorithm})
