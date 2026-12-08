"""Contracts for full-vehicle full-band test scheduling plans and schedule receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from anechoic_lab_index.band_shield_bitmap.contracts import BAND_DEFINITIONS

# Full-band vehicle test defaults to all 12 standard sub-bands (26MHz-40GHz).
FULL_BAND_CODES: tuple[str, ...] = tuple(code for _, code, _, _ in BAND_DEFINITIONS)

PLAN_SINGLE_CHAMBER = "SINGLE_CHAMBER_EARLIEST"
PLAN_MULTI_CHAMBER = "MULTI_CHAMBER_FULL_COVERAGE"


@dataclass(frozen=True)
class VehicleFullBandRequest:
    """Full-vehicle test scheduling request; empty required_bands means all 12 bands."""

    request_id: str
    required_bands: tuple[str, ...] = ()
    min_freq_mhz: float = 26.0
    max_freq_mhz: float = 40000.0
    vehicle_load_kg: float = 0.0
    min_field_vm: float = 150.0
    window_start: int | None = None
    window_end: int | None = None
    transfer_minutes: int = 60
    top_k: int = 8

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "required_bands": list(self.required_bands),
            "min_freq_mhz": self.min_freq_mhz,
            "max_freq_mhz": self.max_freq_mhz,
            "vehicle_load_kg": self.vehicle_load_kg,
            "min_field_vm": self.min_field_vm,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "transfer_minutes": self.transfer_minutes,
            "top_k": self.top_k,
        }


@dataclass(frozen=True)
class ChamberCalibrationVerdict:
    """Calibration conclusion for one chamber scored against the current baseline version."""

    chamber_id: str
    fit_score: float
    calibrated_prob: float
    reason_code: str
    ood_rejected: bool
    baseline_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chamber_id": self.chamber_id,
            "fit_score": self.fit_score,
            "calibrated_prob": self.calibrated_prob,
            "reason_code": self.reason_code,
            "ood_rejected": self.ood_rejected,
            "baseline_version": self.baseline_version,
        }


@dataclass(frozen=True)
class ChamberAssignment:
    """One chamber leg of a plan: which required bands it covers in which slot."""

    chamber_id: str
    name: str
    covered_bands: tuple[str, ...]
    slot_start: int
    slot_end: int
    calibration: ChamberCalibrationVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "chamber_id": self.chamber_id,
            "name": self.name,
            "covered_bands": list(self.covered_bands),
            "slot_start": self.slot_start,
            "slot_end": self.slot_end,
            "calibration": self.calibration.to_dict(),
        }


@dataclass(frozen=True)
class PlanOption:
    """One candidate arrangement (single-chamber earliest or multi-chamber full coverage)."""

    plan_id: str
    plan_type: str
    feasible: bool
    assignments: tuple[ChamberAssignment, ...]
    covered_bands: tuple[str, ...]
    uncovered_bands: tuple[str, ...]
    coverage_ratio: float
    missing_impact: float
    start_min: int | None
    finish_min: int | None
    transfer_count: int
    transfer_minutes_total: int
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "plan_type": self.plan_type,
            "feasible": self.feasible,
            "assignments": [a.to_dict() for a in self.assignments],
            "covered_bands": list(self.covered_bands),
            "uncovered_bands": list(self.uncovered_bands),
            "coverage_ratio": self.coverage_ratio,
            "missing_impact": self.missing_impact,
            "start_min": self.start_min,
            "finish_min": self.finish_min,
            "transfer_count": self.transfer_count,
            "transfer_minutes_total": self.transfer_minutes_total,
            "note": self.note,
        }


@dataclass(frozen=True)
class ScheduleReceipt:
    """Schedule receipt (档期回执) with per-chamber bands and calibration conclusions."""

    receipt_id: str
    request_id: str
    generation: int
    config_hash: str
    baseline_version: str
    status: str
    reason_code: str
    recommended_plan_id: str | None
    recommendation_reason: str
    required_bands: tuple[str, ...]
    plans: tuple[PlanOption, ...]
    excluded_chambers: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_id": self.request_id,
            "generation": self.generation,
            "config_hash": self.config_hash,
            "baseline_version": self.baseline_version,
            "status": self.status,
            "reason_code": self.reason_code,
            "recommended_plan_id": self.recommended_plan_id,
            "recommendation_reason": self.recommendation_reason,
            "required_bands": list(self.required_bands),
            "plans": [p.to_dict() for p in self.plans],
            "excluded_chambers": [dict(item) for item in self.excluded_chambers],
            "created_at": self.created_at,
        }
