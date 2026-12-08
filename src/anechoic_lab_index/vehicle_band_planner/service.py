"""Full-vehicle full-band scheduling: single-chamber vs split-chamber plans and OOD-gated receipts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from anechoic_lab_index.amp_fault_revoker.service import AmpFaultRevokerService
from anechoic_lab_index.band_shield_bitmap.contracts import BitmapSegment
from anechoic_lab_index.test_fit_calibrator.contracts import FitCandidateInput, OodCheckResult
from anechoic_lab_index.test_fit_calibrator.service import TestFitCalibratorService

from .contracts import (
    FULL_BAND_CODES,
    PLAN_MULTI_CHAMBER,
    PLAN_SINGLE_CHAMBER,
    ChamberAssignment,
    ChamberCalibrationVerdict,
    PlanOption,
    ScheduleReceipt,
    VehicleFullBandRequest,
)

_NEUTRAL_ZSCORES: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _EligibleChamber:
    """Internal mutable view of one schedulable chamber for planning."""

    __slots__ = ("chamber_id", "name", "covered_bands", "slots", "verdict")

    def __init__(
        self,
        chamber_id: str,
        name: str,
        covered_bands: tuple[str, ...],
        slots: list[tuple[int, int]],
        verdict: ChamberCalibrationVerdict,
    ) -> None:
        self.chamber_id = chamber_id
        self.name = name
        self.covered_bands = covered_bands
        self.slots = slots
        self.verdict = verdict


class VehicleBandPlannerService:
    """Builds and compares full-band vehicle test arrangements against the live chamber index."""

    def __init__(
        self,
        revoker_service: AmpFaultRevokerService,
        calibrator: TestFitCalibratorService,
    ) -> None:
        self.revoker = revoker_service
        self.calibrator = calibrator

    def _request_ood_check(self, request: VehicleFullBandRequest) -> OodCheckResult:
        """Gate the request itself; OOD requests must never enter the available ranking."""
        probe = FitCandidateInput(
            chamber_id=request.request_id,
            feature_vector=(0.0, 0.0, 0.0, 0.0, 0.0),
            min_freq_mhz=request.min_freq_mhz,
            max_freq_mhz=request.max_freq_mhz,
            required_field_vm=max(request.min_field_vm, 1.0),
            rrf_score=0.0,
            is_valid=True,
        )
        return self.calibrator.check_ood(probe, z_scores=_NEUTRAL_ZSCORES)

    @staticmethod
    def _schedulable_slots(
        slots: list[tuple[int, int]],
        window_start: int | None,
    ) -> list[tuple[int, int]]:
        ready = window_start if window_start is not None else 0
        usable = [s for s in slots if s[0] >= ready]
        usable.sort(key=lambda s: (s[0], s[1]))
        return usable

    @staticmethod
    def _earliest_slot(slots: list[tuple[int, int]], ready_min: int) -> tuple[int, int] | None:
        for start, end in sorted(slots, key=lambda s: (s[0], s[1])):
            if start >= ready_min:
                return (start, end)
        return None

    def _collect_eligible(
        self,
        segment: BitmapSegment,
        request: VehicleFullBandRequest,
        required: tuple[str, ...],
        baseline_version: str,
    ) -> tuple[dict[str, _EligibleChamber], list[dict[str, Any]]]:
        # Retrieval from the band inverted index of the active segment.
        candidate_ids: set[str] = set()
        for band in required:
            candidate_ids.update(segment.band_postings.get(band, ()))

        excluded: list[dict[str, Any]] = []
        eligible: dict[str, _EligibleChamber] = {}
        for cid in sorted(candidate_ids):
            rec = segment.chambers.get(cid)
            if rec is None or rec.deleted:
                continue
            covered = tuple(b for b in required if b in set(rec.canonical_bands))
            if not covered:
                continue
            if rec.max_load_kg < request.vehicle_load_kg:
                excluded.append(
                    {
                        "chamber_id": cid,
                        "reason_code": "LOAD_CAPACITY_INSUFFICIENT",
                        "detail": f"max_load_kg {rec.max_load_kg} < vehicle {request.vehicle_load_kg}",
                    }
                )
                continue
            if rec.max_field_vm < request.min_field_vm:
                excluded.append(
                    {
                        "chamber_id": cid,
                        "reason_code": "FIELD_STRENGTH_INSUFFICIENT",
                        "detail": f"max_field_vm {rec.max_field_vm} < required {request.min_field_vm}",
                    }
                )
                continue
            if request.window_start is not None and request.window_end is not None:
                win = self.revoker.check_window(cid, request.window_start, request.window_end)
                if win.blocked:
                    excluded.append(
                        {
                            "chamber_id": cid,
                            "reason_code": win.reason_code,
                            "blocking_tombstones": list(win.blocking_tombstones),
                        }
                    )
                    continue
            available, rejects = self.revoker.filter_chamber_slots(cid, rec.slots)
            slots = self._schedulable_slots(available, request.window_start)
            if not slots:
                excluded.append(
                    {
                        "chamber_id": cid,
                        "reason_code": rejects[0].reason_code if rejects else "NO_SCHEDULABLE_SLOT",
                        "detail": "no fault-free slot at or after the requested window start",
                    }
                )
                continue
            scored = self.calibrator.score_single(
                FitCandidateInput(
                    chamber_id=cid,
                    feature_vector=(
                        rec.quiet_zone_m,
                        rec.shield_db,
                        rec.max_field_vm,
                        rec.vswr,
                        rec.max_load_kg,
                    ),
                    min_freq_mhz=request.min_freq_mhz,
                    max_freq_mhz=request.max_freq_mhz,
                    required_field_vm=max(request.min_field_vm, 1.0),
                    rrf_score=0.0,
                    is_valid=True,
                )
            )
            if scored.ood_rejected:
                # Out-of-distribution candidates never enter the available ranking.
                excluded.append(
                    {
                        "chamber_id": cid,
                        "reason_code": scored.reason_code,
                        "detail": "calibration OOD gate excluded candidate from ranking",
                    }
                )
                continue
            verdict = ChamberCalibrationVerdict(
                chamber_id=cid,
                fit_score=scored.fit_score,
                calibrated_prob=scored.calibrated_prob,
                reason_code=scored.reason_code,
                ood_rejected=False,
                baseline_version=baseline_version,
            )
            eligible[cid] = _EligibleChamber(
                chamber_id=cid,
                name=rec.name,
                covered_bands=covered,
                slots=slots,
                verdict=verdict,
            )
        return eligible, excluded

    def _build_single_chamber_plan(
        self,
        eligible: dict[str, _EligibleChamber],
        required: tuple[str, ...],
        request: VehicleFullBandRequest,
    ) -> PlanOption:
        ready = request.window_start if request.window_start is not None else 0
        best: tuple[tuple[float, int, float, str], _EligibleChamber, tuple[int, int]] | None = None
        for cid in sorted(eligible):
            info = eligible[cid]
            slot = self._earliest_slot(info.slots, ready)
            if slot is None:
                continue
            key = (-len(info.covered_bands), slot[0], -info.verdict.fit_score, cid)
            if best is None or key < best[0]:
                best = (key, info, slot)
        if best is None:
            return PlanOption(
                plan_id="PLAN-A",
                plan_type=PLAN_SINGLE_CHAMBER,
                feasible=False,
                assignments=(),
                covered_bands=(),
                uncovered_bands=required,
                coverage_ratio=0.0,
                missing_impact=1.0,
                start_min=None,
                finish_min=None,
                transfer_count=0,
                transfer_minutes_total=0,
                note="无可用单舱档期",
            )
        _, info, slot = best
        covered_set = set(info.covered_bands)
        uncovered = tuple(b for b in required if b not in covered_set)
        coverage = len(info.covered_bands) / max(len(required), 1)
        assignment = ChamberAssignment(
            chamber_id=info.chamber_id,
            name=info.name,
            covered_bands=info.covered_bands,
            slot_start=slot[0],
            slot_end=slot[1],
            calibration=info.verdict,
        )
        note = (
            f"单舱先测：{info.chamber_id} 覆盖 {len(info.covered_bands)}/{len(required)} 频段，"
            f"最早 {slot[0]} 开工"
        )
        if uncovered:
            note += f"，缺测 {len(uncovered)} 频段"
        return PlanOption(
            plan_id="PLAN-A",
            plan_type=PLAN_SINGLE_CHAMBER,
            feasible=True,
            assignments=(assignment,),
            covered_bands=info.covered_bands,
            uncovered_bands=uncovered,
            coverage_ratio=round(coverage, 6),
            missing_impact=round(1.0 - coverage, 6),
            start_min=slot[0],
            finish_min=slot[1],
            transfer_count=0,
            transfer_minutes_total=0,
            note=note,
        )

    def _build_multi_chamber_plan(
        self,
        eligible: dict[str, _EligibleChamber],
        required: tuple[str, ...],
        request: VehicleFullBandRequest,
    ) -> PlanOption:
        remaining = set(required)
        ready = request.window_start if request.window_start is not None else 0
        assignments: list[ChamberAssignment] = []
        used: set[str] = set()
        transfer = max(int(request.transfer_minutes), 0)

        while remaining:
            best: tuple[tuple[int, int, float, str], _EligibleChamber, tuple[int, int], tuple[str, ...]] | None = None
            for cid in sorted(eligible):
                if cid in used:
                    continue
                info = eligible[cid]
                new_bands = tuple(b for b in required if b in remaining and b in set(info.covered_bands))
                if not new_bands:
                    continue
                slot = self._earliest_slot(info.slots, ready)
                if slot is None:
                    continue
                key = (-len(new_bands), slot[0], -info.verdict.fit_score, cid)
                if best is None or key < best[0]:
                    best = (key, info, slot, new_bands)
            if best is None:
                break
            _, info, slot, new_bands = best
            assignments.append(
                ChamberAssignment(
                    chamber_id=info.chamber_id,
                    name=info.name,
                    covered_bands=new_bands,
                    slot_start=slot[0],
                    slot_end=slot[1],
                    calibration=info.verdict,
                )
            )
            used.add(info.chamber_id)
            remaining -= set(new_bands)
            ready = slot[1] + transfer

        covered_ordered = tuple(b for b in required if b not in remaining)
        if remaining:
            uncovered = tuple(b for b in required if b in remaining)
            return PlanOption(
                plan_id="PLAN-B",
                plan_type=PLAN_MULTI_CHAMBER,
                feasible=False,
                assignments=tuple(assignments),
                covered_bands=covered_ordered,
                uncovered_bands=uncovered,
                coverage_ratio=round(len(covered_ordered) / max(len(required), 1), 6),
                missing_impact=round(len(uncovered) / max(len(required), 1), 6),
                start_min=assignments[0].slot_start if assignments else None,
                finish_min=assignments[-1].slot_end if assignments else None,
                transfer_count=max(len(assignments) - 1, 0),
                transfer_minutes_total=max(len(assignments) - 1, 0) * transfer,
                note=f"拆舱补齐不可行：频段 {list(uncovered)} 在当前索引内无可用舱",
            )
        transfer_count = max(len(assignments) - 1, 0)
        return PlanOption(
            plan_id="PLAN-B",
            plan_type=PLAN_MULTI_CHAMBER,
            feasible=True,
            assignments=tuple(assignments),
            covered_bands=covered_ordered,
            uncovered_bands=(),
            coverage_ratio=1.0,
            missing_impact=0.0,
            start_min=assignments[0].slot_start,
            finish_min=assignments[-1].slot_end,
            transfer_count=transfer_count,
            transfer_minutes_total=transfer_count * transfer,
            note=(
                f"拆舱补齐：{len(assignments)} 舱覆盖全部 {len(required)} 频段，"
                f"转场 {transfer_count} 次共 {transfer_count * transfer} 分钟，"
                f"{assignments[-1].slot_end} 完工"
            ),
        )

    @staticmethod
    def _recommend(
        plan_a: PlanOption,
        plan_b: PlanOption,
        request: VehicleFullBandRequest,
    ) -> tuple[str, str]:
        if plan_a.feasible and plan_a.missing_impact <= 0.0:
            return plan_a.plan_id, "单舱即可覆盖全部需求频段，无需转场，推荐单舱先测"
        if plan_b.feasible:
            deadline = request.window_end
            if (
                deadline is not None
                and plan_b.finish_min is not None
                and plan_b.finish_min > deadline
                and plan_a.feasible
                and plan_a.finish_min is not None
                and plan_a.finish_min <= deadline
            ):
                reason = (
                    f"拆舱补齐 {plan_b.finish_min} 完工超出档期窗口 {deadline}；"
                    f"单舱先测 {plan_a.finish_min} 完工，覆盖 {len(plan_a.covered_bands)} 频段，"
                    f"缺测 {list(plan_a.uncovered_bands)} 已列入回执"
                )
                return plan_a.plan_id, reason
            reason = (
                f"单舱缺测影响 {plan_a.missing_impact:.1%}（缺测 {list(plan_a.uncovered_bands)}），"
                f"拆舱补齐仅增加转场 {plan_b.transfer_minutes_total} 分钟、"
                f"{plan_b.finish_min} 完工，推荐拆舱补齐"
            )
            return plan_b.plan_id, reason
        if plan_a.feasible:
            reason = (
                f"拆舱补齐不可行（{plan_b.note}）；推荐单舱先测，"
                f"覆盖 {len(plan_a.covered_bands)} 频段，缺测 {list(plan_a.uncovered_bands)}"
            )
            return plan_a.plan_id, reason
        return "", "两方案均不可行"

    def plan(
        self,
        segment: BitmapSegment,
        request: VehicleFullBandRequest,
        baseline_version: str = "",
    ) -> ScheduleReceipt:
        required = tuple(request.required_bands) if request.required_bands else FULL_BAND_CODES
        created_at = _utc_now()
        receipt_seed = json.dumps(
            {
                "req": request.to_dict(),
                "required": list(required),
                "gen": segment.generation,
                "cfg": segment.config_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        receipt_id = f"SCHED-G{segment.generation}-{hashlib.sha256(receipt_seed).hexdigest()[:10]}"

        ood = self._request_ood_check(request)
        if ood.rejected:
            return ScheduleReceipt(
                receipt_id=receipt_id,
                request_id=request.request_id,
                generation=segment.generation,
                config_hash=segment.config_hash,
                baseline_version=baseline_version,
                status="OOD_REJECTED",
                reason_code=ood.reason_code,
                recommended_plan_id=None,
                recommendation_reason=f"分布外请求拒识：{ood.detail}，不进入可用排序",
                required_bands=required,
                plans=(),
                excluded_chambers=(),
                created_at=created_at,
            )

        eligible, excluded = self._collect_eligible(segment, request, required, baseline_version)
        if not eligible:
            return ScheduleReceipt(
                receipt_id=receipt_id,
                request_id=request.request_id,
                generation=segment.generation,
                config_hash=segment.config_hash,
                baseline_version=baseline_version,
                status="NO_AVAILABLE_CHAMBER",
                reason_code="NO_ELIGIBLE_CHAMBER",
                recommended_plan_id=None,
                recommendation_reason="当前索引内无满足载重/场强/档期条件的可用暗室",
                required_bands=required,
                plans=(),
                excluded_chambers=tuple(excluded),
                created_at=created_at,
            )

        plan_a = self._build_single_chamber_plan(eligible, required, request)
        plan_b = self._build_multi_chamber_plan(eligible, required, request)
        recommended_id, reason = self._recommend(plan_a, plan_b, request)
        status = "OK" if recommended_id else "NO_AVAILABLE_CHAMBER"
        return ScheduleReceipt(
            receipt_id=receipt_id,
            request_id=request.request_id,
            generation=segment.generation,
            config_hash=segment.config_hash,
            baseline_version=baseline_version,
            status=status,
            reason_code="PLAN_RECOMMENDED" if recommended_id else "NO_FEASIBLE_PLAN",
            recommended_plan_id=recommended_id or None,
            recommendation_reason=reason,
            required_bands=required,
            plans=(plan_a, plan_b),
            excluded_chambers=tuple(excluded),
            created_at=created_at,
        )
