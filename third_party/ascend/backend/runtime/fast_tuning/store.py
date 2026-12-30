"""Bounded runtime/seed experience using one JSON format, never pickle."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid
import warnings

from .schema import Access, CoarseFeatures, KernelDescriptor, Parameter, ParameterAction, TensorSpec


SCHEMA = 1


def plain(value):
    if is_dataclass(value):
        result = {field.name: plain(getattr(value, field.name)) for field in fields(value)}
        if isinstance(value, Access) and value.coordinate_map is None:
            # Keep the on-disk description and fingerprint of existing affine accesses.
            del result["coordinate_map"]
        return result
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if value is None or type(value) in (int, float, str, bool):
        return value
    raise TypeError(f"unsupported experience value: {type(value).__name__}")


def fingerprint(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def descriptor_from_dict(d):
    accesses = tuple(Access(a["direction"], a["tensor"],
                            TensorSpec(tuple(a["tensor_spec"]["shape"]), a["tensor_spec"]["dtype"],
                                       tuple(a["tensor_spec"]["stride"])),
                            tuple(a["domain"]), tuple(a["coordinates"]), tuple(a["element_steps"]), a["screening"],
                            a.get("coordinate_map"))
                     for a in d["accesses"])
    parameters = tuple(Parameter(p["name"], p["state"], frozenset(
        ParameterAction(a["position"], tuple(a["domain"]), a["axis"], frozenset(a["properties"]), a["relation"])
        for a in p["actions"]), p["complete"]) for p in d["parameters"])
    return KernelDescriptor(d["kernel_ref"], tuple(d["environment"]), tuple(d["domain"]), accesses, parameters,
                            CoarseFeatures(**d["features"]), frozenset(d["operations"]), d["compute_dtype"],
                            frozenset(d.get("reduction_ops", ())), _tuples(d.get("reduction_results", [])),
                            _tuples(d.get("constraints", [])))


class ExperienceStore:
    def __init__(self, path=None, *, max_records=256, max_bytes=4 * 1024 * 1024):
        if any(type(v) is not int or v <= 0 for v in (max_records, max_bytes)):
            raise ValueError("store bounds must be positive integers")
        self.path = Path(path) if path else None
        self.max_records, self.max_bytes = max_records, max_bytes
        self._lock = threading.RLock()
        self.records = self._load()

    def _load(self):
        try:
            if self.path is None or not self.path.exists():
                return []
            if self.path.stat().st_size > self.max_bytes:
                warnings.warn("Fast tuning experience file exceeds configured size; ignoring it.")
                return []
            data = json.loads(self.path.read_text())
            if data.get("schema") != SCHEMA:
                return []
            records = data["records"][-self.max_records:]
            result = []
            for r in records:
                desc = descriptor_from_dict(r["description"])
                if r["description_id"] != fingerprint(desc):
                    continue
                if not r["configs"] or any(not math.isfinite(float(c["ms"])) or c["ms"] <= 0 for c in r["configs"]):
                    continue
                result.append(r)
            return result
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            warnings.warn("Invalid fast tuning experience file; starting with an empty library.")
            return []

    def _bounded(self, records):
        unique = {r["id"]: r for r in records}
        selected = sorted(unique.values(), key=lambda r: r["created_ns"])[-self.max_records:]
        while selected:
            data = json.dumps({"schema": SCHEMA, "records": selected}, ensure_ascii=False,
                              sort_keys=True, allow_nan=False)
            if len(data.encode()) <= self.max_bytes:
                break
            selected.pop(0)
        return selected

    @contextmanager
    def _file_lock(self):
        if self.path is None:
            yield
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def snapshot(self):
        with self._lock:
            return list(self.records)

    def record(self, description, timings, *, search, attempted, parents=(), keep=2, operator_name=None):
        """Only actual finite benchmark results enter the experience library."""
        successful = []
        for cfg, timing in timings.items():
            samples = timing if isinstance(timing, (list, tuple)) else (timing,)
            if not samples or not all(math.isfinite(float(v)) and float(v) > 0 for v in samples):
                continue
            if getattr(cfg, "ir_override", None) is not None or getattr(cfg, "ubtune_cfg", None):
                continue
            hook = getattr(cfg, "pre_hook", None)
            successful.append({"kwargs": plain(cfg.kwargs), "options": plain(cfg.all_kwargs()),
                               "pre_hook": None if hook is None else getattr(hook, "__qualname__", type(hook).__name__),
                               "ms": float(samples[0])})
        if not successful:
            return None
        successful.sort(key=lambda r: (r["ms"], json.dumps(r["options"], sort_keys=True)))
        record = {"id": uuid.uuid4().hex, "description_id": fingerprint(description),
                  "description": plain(description), "configs": successful[:keep],
                  "search": {"mode": search, "attempted": int(attempted), "successful": len(successful)},
                  "parents": sorted(set(parents)), "created_ns": time.time_ns(), "operator_name": operator_name}
        with self._lock:
            try:
                with self._file_lock():
                    selected = self._bounded(self._load() + self.records + [record])
                    self.records = selected
                    if self.path is not None:
                        serialized = json.dumps({"schema": SCHEMA, "records": selected}, ensure_ascii=False,
                                                sort_keys=True, allow_nan=False)
                        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False,
                                                         prefix=self.path.name + ".") as temp:
                            temp.write(serialized)
                            temp.flush()
                            os.fsync(temp.fileno())
                            tmp_name = temp.name
                        try:
                            os.replace(tmp_name, self.path)
                        finally:
                            if os.path.exists(tmp_name):
                                os.unlink(tmp_name)
            except OSError as exc:
                self.records = self._bounded(self.records + [record])
                warnings.warn(f"Experience persistence failed; retaining bounded memory history: {exc}")
        return record["id"] if any(r["id"] == record["id"] for r in self.records) else None
