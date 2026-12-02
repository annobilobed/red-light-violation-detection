"""Analysis configuration (plain dataclasses, JSON round-trippable).

One configuration describes one camera view with one approach: a stop line,
the side vehicles approach from, an optional approach zone, the signal head
that applies to that approach, and the detector settings.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional

# COCO class names used by the stock YOLO models. Fine-tuned models must use
# the same names (or set `vehicle_classes` accordingly).
DEFAULT_VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]


@dataclass
class SignalConfig:
    # Signal-head rectangle in pixels: x, y, w, h.
    roi: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    # "vertical" (red on top), "horizontal" (red on the left) or "custom".
    layout: str = "vertical"
    # Only for layout == "custom": {"red": [x,y,w,h], "amber": [...], "green": [...]}
    lamps: Optional[dict[str, list[int]]] = None
    # HSV thresholds (OpenCV scale: H 0-180, S and V 0-255). Defaults come
    # from calibrating on 1187 real (non-Cape Coast, MIT-licensed) signal-head
    # crops; tune them per site with the calibration tool on the Configure page.
    sat_min: int = 70
    val_min: int = 80
    # Minimum fraction of lit, correctly coloured pixels in a lamp to call it on.
    min_score: float = 0.08
    # The winning lamp must beat the runner-up by this much, else "uncertain".
    margin: float = 0.04
    # Safety guard: the chosen lamp's brightest pixels (95th percentile of V)
    # must reach this. Lit lamps are light sources; foliage or a green vehicle
    # in front of the signal usually is not. Not tuned by calibration.
    peak_min: int = 130
    # Over-exposed lamps (white centre, thin coloured rim): accept a lamp when
    # its bright core AND its (weak) colour score both single it out.
    core_agreement: bool = True
    core_val: int = 200        # V at or above this counts as "very bright"
    core_min: float = 0.05     # min share of very bright pixels in the lamp
    core_margin: float = 0.03  # lead over the next-brightest lamp
    weak_min: float = 0.005    # min colour score for the agreeing lamp
    # Optional night fallback: if no lamp shows colour, call the lamp that is
    # clearly brighter than the others (by position only). Off by default.
    brightness_fallback: bool = False
    brightness_ratio: float = 1.6
    # Temporal smoothing.
    min_stable_frames: int = 3      # shorter colour runs become "uncertain"
    bridge_gap_s: float = 0.5       # uncertain gaps this short, with the SAME
                                    # colour on both sides, take that colour
    # Optional CNN classifier (evaluation/train_signal_classifier.py).
    # reader: "hsv" (colour rules only), "cnn" (classifier only), "hybrid"
    # (combined; a conflict gives "uncertain"; a confident "none" from the
    # classifier vetoes the colour rules) or "agree" (both must agree).
    reader: str = "hsv"
    classifier: Optional[str] = None
    # 0.9 removed the only wrong colour on the real held-out crops (0.8 had one).
    classifier_conf: float = 0.9
    # Frames a person labelled for calibration: [{"t": 12.4, "state": "red"}, ...]
    samples: list[dict] = field(default_factory=list)


@dataclass
class CrossingConfig:
    # Stop line, two points [[x1, y1], [x2, y2]].
    stop_line: list[list[float]] = field(default_factory=lambda: [[0, 0], [1, 0]])
    # Any point on the side vehicles approach FROM (before the line).
    approach_point: list[float] = field(default_factory=lambda: [0, 1])
    # Optional polygon: only vehicles whose anchor was inside it before
    # crossing count (e.g. the approach lanes).
    approach_zone: Optional[list[list[float]]] = None
    # Hysteresis band around the line, pixels.
    line_margin_px: float = 3.0
    # A track must be seen this many times on the approach side before a
    # crossing is accepted (guards against ID switches inside the junction).
    min_approach_frames: int = 3
    # Allowed overshoot beyond the ends of the stop-line segment (fraction of
    # its length) when deciding whether the crossing point lies on the line.
    segment_tolerance: float = 0.05
    # A crossing counts as a potential violation only if it happened more
    # than this many seconds after the red onset. 0 = strictly after.
    red_grace_s: float = 0.0


@dataclass
class DetectorConfig:
    model: str = "yolo11n.pt"
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    device: Optional[str] = None
    # bytetrack | botsort_static | botsort_reid | botsort (see detectors.TRACKERS)
    tracker: str = "bytetrack"
    vehicle_classes: list[str] = field(default_factory=lambda: list(DEFAULT_VEHICLE_CLASSES))


@dataclass
class EvidenceConfig:
    pre_s: float = 3.0
    post_s: float = 3.0
    # Also render evidence for crossings made while the signal was unreadable.
    include_signal_uncertain: bool = True
    h264: bool = True


@dataclass
class AnalysisConfig:
    signal: SignalConfig = field(default_factory=SignalConfig)
    crossing: CrossingConfig = field(default_factory=CrossingConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    frame_stride: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AnalysisConfig":
        data = data or {}

        if not isinstance(data, dict):
            raise ConfigError("configuration must be an object")

        def build(klass, values):
            values = values or {}
            if not isinstance(values, dict):
                raise ConfigError(f"{klass.__name__} must be an object")
            known = {f.name for f in fields(klass)}
            return klass(**{k: v for k, v in values.items() if k in known})

        return cls(
            signal=build(SignalConfig, data.get("signal")),
            crossing=build(CrossingConfig, data.get("crossing")),
            detector=build(DetectorConfig, data.get("detector")),
            evidence=build(EvidenceConfig, data.get("evidence")),
            frame_stride=data.get("frame_stride", 1),
        )

    def check(self) -> "AnalysisConfig":
        """Check types and ranges of every value (input from the API is
        untrusted). Coerces numbers in place; raises ConfigError with a
        readable message. Returns self."""
        _check_config(self)
        return self

    def validate(self) -> list[str]:
        """Return a list of human-readable problems (empty if usable)."""
        problems = []
        (x1, y1), (x2, y2) = self.crossing.stop_line
        if (x1, y1) == (x2, y2):
            problems.append("Stop line is not set (its two points are identical).")
        r = self.signal.roi
        if self.signal.layout != "custom" and (len(r) != 4 or r[2] <= 2 or r[3] <= 2):
            problems.append("Signal region is not set.")
        if self.signal.reader not in ("hsv", "cnn", "hybrid", "agree"):
            problems.append("Signal reader must be hsv, cnn, hybrid or agree.")
        elif self.signal.reader != "hsv":
            from pathlib import Path
            if not self.signal.classifier or not Path(self.signal.classifier).exists():
                problems.append("The CNN signal reader needs a trained classifier file (signal.classifier).")
        if self.signal.layout == "custom":
            lamps = self.signal.lamps or {}
            for c in ("red", "amber", "green"):
                if c not in lamps:
                    problems.append(f"Custom layout needs a {c} lamp rectangle.")
        if not problems:
            from .geometry import signed_distance
            d = signed_distance(tuple(self.crossing.approach_point), (x1, y1), (x2, y2))
            if abs(d) < 1:
                problems.append("Approach point lies on the stop line; place it on the approach side.")
        return problems


# --------------------------------------------------------------------------
# Strict checking of untrusted configuration values
# --------------------------------------------------------------------------

class ConfigError(ValueError):
    pass


DEVICE_RE = re.compile(r"^(cpu|mps|cuda(:\d{1,2})?|\d{1,2}(,\d{1,2}){0,7})$")
_LAMP_COLOURS = ("red", "amber", "green")


def _num(name, v, lo, hi, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{name} must be a number")
    if not math.isfinite(v) or v < lo or v > hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}")
    if integer:
        if float(v) != int(v):
            raise ConfigError(f"{name} must be a whole number")
        return int(v)
    return float(v)


def _bool(name, v):
    if not isinstance(v, bool):
        raise ConfigError(f"{name} must be true or false")
    return v


def _point(name, v, lim=100000):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ConfigError(f"{name} must be a point [x, y]")
    return [_num(f"{name} x", v[0], -lim, lim), _num(f"{name} y", v[1], -lim, lim)]


def _rect(name, v, lim=100000):
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ConfigError(f"{name} must be a rectangle [x, y, w, h]")
    x, y, w, h = (_num(f"{name}[{i}]", a, -lim if i < 2 else 0, lim, integer=False) for i, a in enumerate(v))
    return [int(round(x)), int(round(y)), int(round(w)), int(round(h))]


def _str(name, v, maxlen, optional=False):
    if v is None and optional:
        return None
    if not isinstance(v, str) or len(v) > maxlen:
        raise ConfigError(f"{name} must be text of at most {maxlen} characters")
    return v


def _check_config(c: "AnalysisConfig") -> None:
    s = c.signal
    s.roi = _rect("signal.roi", s.roi)
    if s.layout not in ("vertical", "horizontal", "custom"):
        raise ConfigError("signal.layout must be vertical, horizontal or custom")
    if s.lamps is not None:
        if not isinstance(s.lamps, dict) or not set(s.lamps) <= set(_LAMP_COLOURS):
            raise ConfigError("signal.lamps must map red/amber/green to rectangles")
        s.lamps = {k: _rect(f"signal.lamps.{k}", v) for k, v in s.lamps.items()}
    for k in ("sat_min", "val_min", "core_val", "peak_min"):
        setattr(s, k, _num(f"signal.{k}", getattr(s, k), 0, 255, integer=True))
    for k in ("min_score", "margin", "core_min", "core_margin", "weak_min"):
        setattr(s, k, _num(f"signal.{k}", getattr(s, k), 0, 1))
    s.brightness_ratio = _num("signal.brightness_ratio", s.brightness_ratio, 1, 10)
    s.classifier_conf = _num("signal.classifier_conf", s.classifier_conf, 0.5, 0.999)
    s.min_stable_frames = _num("signal.min_stable_frames", s.min_stable_frames, 1, 300, integer=True)
    s.bridge_gap_s = _num("signal.bridge_gap_s", s.bridge_gap_s, 0, 10)
    s.core_agreement = _bool("signal.core_agreement", s.core_agreement)
    s.brightness_fallback = _bool("signal.brightness_fallback", s.brightness_fallback)
    if s.reader not in ("hsv", "cnn", "hybrid", "agree"):
        raise ConfigError("signal.reader must be hsv, cnn, hybrid or agree")
    s.classifier = _str("signal.classifier", s.classifier, 1000, optional=True)
    if not isinstance(s.samples, list) or len(s.samples) > 500:
        raise ConfigError("signal.samples must be a list of at most 500 labelled frames")
    clean = []
    for i, smp in enumerate(s.samples):
        if not isinstance(smp, dict) or str(smp.get("state", "")).lower() not in ("red", "amber", "yellow", "green"):
            raise ConfigError(f"signal.samples[{i}] needs a state of red, amber or green")
        clean.append({"t": _num(f"signal.samples[{i}].t", smp.get("t"), 0, 1e7), "state": str(smp["state"]).lower()})
    s.samples = clean

    x = c.crossing
    if not isinstance(x.stop_line, (list, tuple)) or len(x.stop_line) != 2:
        raise ConfigError("crossing.stop_line must be two points")
    x.stop_line = [_point("crossing.stop_line", p) for p in x.stop_line]
    x.approach_point = _point("crossing.approach_point", x.approach_point)
    if x.approach_zone is not None:
        if not isinstance(x.approach_zone, (list, tuple)) or not 3 <= len(x.approach_zone) <= 100:
            raise ConfigError("crossing.approach_zone must have 3 to 100 points")
        x.approach_zone = [_point("crossing.approach_zone", p) for p in x.approach_zone]
    x.line_margin_px = _num("crossing.line_margin_px", x.line_margin_px, 0, 200)
    x.min_approach_frames = _num("crossing.min_approach_frames", x.min_approach_frames, 1, 1000, integer=True)
    x.segment_tolerance = _num("crossing.segment_tolerance", x.segment_tolerance, 0, 1)
    x.red_grace_s = _num("crossing.red_grace_s", x.red_grace_s, 0, 5)

    d = c.detector
    d.model = _str("detector.model", d.model, 1000)
    d.conf = _num("detector.conf", d.conf, 0.01, 0.99)
    d.iou = _num("detector.iou", d.iou, 0.05, 0.95)
    d.imgsz = _num("detector.imgsz", d.imgsz, 160, 1920, integer=True)
    if d.device is not None and (not isinstance(d.device, str) or not DEVICE_RE.match(d.device)):
        raise ConfigError("detector.device must be cpu, mps, cuda, cuda:N or GPU numbers such as 0 or 0,1")
    d.tracker = _str("detector.tracker", d.tracker, 200)
    if (not isinstance(d.vehicle_classes, list) or not 1 <= len(d.vehicle_classes) <= 30
            or not all(isinstance(v, str) and 0 < len(v) <= 50 for v in d.vehicle_classes)):
        raise ConfigError("detector.vehicle_classes must be a list of 1 to 30 class names")

    e = c.evidence
    e.pre_s = _num("evidence.pre_s", e.pre_s, 0, 30)
    e.post_s = _num("evidence.post_s", e.post_s, 0, 30)
    e.include_signal_uncertain = _bool("evidence.include_signal_uncertain", e.include_signal_uncertain)
    e.h264 = _bool("evidence.h264", e.h264)
    c.frame_stride = _num("frame_stride", c.frame_stride, 1, 30, integer=True)
