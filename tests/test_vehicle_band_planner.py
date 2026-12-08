"""Unit tests for vehicle_band_planner: full-band scheduling plans, OOD gating, and receipts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from anechoic_lab_index.scheduler import AnechoicLabOrchestrator
from anechoic_lab_index.vehicle_band_planner.contracts import FULL_BAND_CODES


def _make_orch(tmp: str) -> AnechoicLabOrchestrator:
    return AnechoicLabOrchestrator(
        db_path=Path(tmp) / "planner.sqlite",
        export_dir=Path(tmp) / "exports",
    )


def _full_band_request(**overrides) -> dict:
    req = {
        "request_id": "REQ-TEST",
        "vehicle_load_kg": 2400.0,
        "min_field_vm": 150.0,
        "window_start": 480,
        "window_end": 960,
        "transfer_minutes": 60,
    }
    req.update(overrides)
    return req


class TestVehicleBandPlanner(unittest.TestCase):
    def test_split_recommended_when_single_chamber_cannot_cover_all_bands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            receipt = orch.plan_vehicle_full_band_test(_full_band_request())

            self.assertEqual(receipt["status"], "OK")
            self.assertEqual(receipt["reason_code"], "PLAN_RECOMMENDED")
            self.assertEqual(receipt["required_bands"], list(FULL_BAND_CODES))
            self.assertEqual(receipt["recommended_plan_id"], "PLAN-B")

            plan_a, plan_b = receipt["plans"]
            # 单舱先测：最早开工但缺测 B11/B12
            self.assertEqual(plan_a["plan_type"], "SINGLE_CHAMBER_EARLIEST")
            self.assertTrue(plan_a["feasible"])
            self.assertEqual(plan_a["assignments"][0]["chamber_id"], "ALSE-10M-EV2")
            self.assertEqual(plan_a["start_min"], 480)
            self.assertEqual(plan_a["uncovered_bands"], ["B11_KA_26G5_33G", "B12_Q_33G_40G"])
            self.assertAlmostEqual(plan_a["missing_impact"], 2.0 / 12.0, places=6)

            # 拆舱补齐：EV2 + M2 链式排期，含 60 分钟转场
            self.assertEqual(plan_b["plan_type"], "MULTI_CHAMBER_FULL_COVERAGE")
            self.assertTrue(plan_b["feasible"])
            self.assertEqual(plan_b["coverage_ratio"], 1.0)
            legs = plan_b["assignments"]
            self.assertEqual([leg["chamber_id"] for leg in legs], ["ALSE-10M-EV2", "OTA-V2X-M2"])
            self.assertEqual(legs[0]["slot_start"], 480)
            self.assertEqual(legs[1]["slot_start"], legs[0]["slot_end"] + 60)
            self.assertEqual(plan_b["transfer_count"], 1)
            self.assertEqual(plan_b["transfer_minutes_total"], 60)
            self.assertEqual(plan_b["finish_min"], 780)
            self.assertIn("B11_KA_26G5_33G", legs[1]["covered_bands"])
            self.assertIn("B12_Q_33G_40G", legs[1]["covered_bands"])

    def test_receipt_lists_per_chamber_bands_and_calibration_conclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            receipt = orch.plan_vehicle_full_band_test(_full_band_request())

            self.assertTrue(receipt["receipt_id"].startswith("SCHED-G"))
            self.assertEqual(
                receipt["baseline_version"],
                f"G{receipt['generation']}:{receipt['config_hash']}",
            )
            for plan in receipt["plans"]:
                for assignment in plan["assignments"]:
                    self.assertTrue(assignment["covered_bands"])
                    calib = assignment["calibration"]
                    self.assertEqual(calib["reason_code"], "CALIBRATED_OK")
                    self.assertFalse(calib["ood_rejected"])
                    self.assertEqual(calib["baseline_version"], receipt["baseline_version"])
                    self.assertGreater(calib["calibrated_prob"], 0.0)
                    self.assertLess(calib["calibrated_prob"], 1.0)

    def test_single_chamber_recommended_when_split_exceeds_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            receipt = orch.plan_vehicle_full_band_test(_full_band_request(window_end=700))

            self.assertEqual(receipt["status"], "OK")
            self.assertEqual(receipt["recommended_plan_id"], "PLAN-A")
            plan_a, plan_b = receipt["plans"]
            self.assertLessEqual(plan_a["finish_min"], 700)
            self.assertGreater(plan_b["finish_min"], 700)
            self.assertIn("缺测", receipt["recommendation_reason"])

    def test_ood_request_never_enters_available_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            receipt = orch.plan_vehicle_full_band_test(
                _full_band_request(min_freq_mhz=77000.0, max_freq_mhz=81000.0)
            )
            self.assertEqual(receipt["status"], "OOD_REJECTED")
            self.assertEqual(receipt["reason_code"], "OOD_FREQUENCY_BAND")
            self.assertEqual(receipt["plans"], [])
            self.assertIsNone(receipt["recommended_plan_id"])

            bad_field = orch.plan_vehicle_full_band_test(_full_band_request(min_field_vm=999.0))
            self.assertEqual(bad_field["status"], "OOD_REJECTED")
            self.assertEqual(bad_field["reason_code"], "OOD_FIELD_STRENGTH")
            self.assertEqual(bad_field["plans"], [])

    def test_split_infeasible_falls_back_to_single_with_missing_bands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            # 5000kg 整车只有 EV2 承载得起，B11/B12 无舱可补
            receipt = orch.plan_vehicle_full_band_test(_full_band_request(vehicle_load_kg=5000.0))
            self.assertEqual(receipt["status"], "OK")
            self.assertEqual(receipt["recommended_plan_id"], "PLAN-A")
            plan_a, plan_b = receipt["plans"]
            self.assertEqual(plan_a["assignments"][0]["chamber_id"], "ALSE-10M-EV2")
            self.assertFalse(plan_b["feasible"])
            self.assertEqual(plan_b["uncovered_bands"], ["B11_KA_26G5_33G", "B12_Q_33G_40G"])
            excluded_ids = {item["chamber_id"] for item in receipt["excluded_chambers"]}
            self.assertIn("OTA-V2X-M2", excluded_ids)

    def test_fault_tombstone_excludes_chamber_from_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            orch.apply_faults_and_publish(
                faults=[
                    {
                        "tombstone_id": "TS-EV2-FAULT",
                        "chamber_id": "ALSE-10M-EV2",
                        "amp_unit": "PA-EV-01",
                        "start_min": 480,
                        "end_min": 1020,
                        "reason_code": "AMP_PA_FAULT",
                    }
                ]
            )
            receipt = orch.plan_vehicle_full_band_test(_full_band_request())
            excluded = {item["chamber_id"]: item for item in receipt["excluded_chambers"]}
            self.assertIn("ALSE-10M-EV2", excluded)
            self.assertEqual(excluded["ALSE-10M-EV2"]["reason_code"], "AMP_PA_FAULT")
            plan_a, plan_b = receipt["plans"]
            self.assertNotEqual(plan_a["assignments"][0]["chamber_id"], "ALSE-10M-EV2")
            self.assertTrue(plan_b["feasible"])
            self.assertEqual(plan_b["coverage_ratio"], 1.0)

    def test_baseline_invalidated_immediately_and_rescored_per_current_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            first = orch.query_and_calibrate({"query_id": "Q-V1", "required_bands": ["V2X-C"]})
            version_v1 = first["baseline_version"]
            self.assertEqual(version_v1, orch.calibrator.baseline_version)

            # 索引更新（新世代）后旧校准基线立即失效并切换到新世代版本
            orch.ingest_and_publish(
                events=[
                    {
                        "event_id": "E-NEW-CHAMBER",
                        "chamber_id": "ALSE-10M-C9",
                        "bands": ["B11_KA_26G5_33G", "B12_Q_33G_40G"],
                        "max_load_kg": 4000.0,
                        "max_field_vm": 200.0,
                    }
                ]
            )
            version_v2 = orch.calibrator.baseline_version
            self.assertIsNotNone(version_v2)
            self.assertNotEqual(version_v1, version_v2)

            # 故障撤排提交新世代：旧基线即时失效（下一次查询前为 None）
            orch.apply_faults_and_publish(
                faults=[
                    {
                        "tombstone_id": "TS-C9-CAL",
                        "chamber_id": "ALSE-10M-C9",
                        "amp_unit": "PA-Q-09",
                        "start_min": 9600,
                        "end_min": 9720,
                        "reason_code": "CAL_EXPIRED",
                    }
                ]
            )
            self.assertIsNone(orch.calibrator.baseline_version)

            # 每次查询都按当前版本评分
            third = orch.query_and_calibrate({"query_id": "Q-V3", "required_bands": ["V2X-C"]})
            seg = orch.active_segment
            version_v3 = f"G{seg.generation}:{seg.config_hash}"
            self.assertEqual(third["baseline_version"], version_v3)
            self.assertNotEqual(version_v2, version_v3)

            receipt = orch.plan_vehicle_full_band_test(_full_band_request())
            self.assertEqual(receipt["baseline_version"], version_v3)
            for plan in receipt["plans"]:
                for assignment in plan["assignments"]:
                    self.assertEqual(assignment["calibration"]["baseline_version"], version_v3)

    def test_offline_eval_alias_recall_matches_online(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = _make_orch(tmp)
            alias_query = {
                "query_id": "Q-ALIAS-CONSISTENCY",
                "required_bands": ["V2X-C", "mmwave-q"],
                "min_freq_mhz": 26.0,
                "max_freq_mhz": 40000.0,
                "required_load_kg": 0.0,
                "min_field_vm": 100.0,
                "window_start": 600,
                "window_end": 720,
            }
            online = orch.query_and_calibrate(dict(alias_query))
            online_ids = [h["chamber_id"] for h in online["search"]["hits"]]
            self.assertTrue(online_ids)

            # 以在线命中为真值：离线别名召回一致时 Recall@K 必须为 1.0
            eval_query = dict(alias_query)
            eval_query["relevant_chambers"] = {cid: 1.0 for cid in online_ids}
            summary = orch.evaluate_sample_queries([eval_query], k=5)
            metric = summary["per_query"][0]
            self.assertEqual(metric["status_code"], "OK")
            self.assertEqual(metric["recall_at_k"], 1.0)
            self.assertEqual(metric["hit_count"], len(online_ids))


if __name__ == "__main__":
    unittest.main()
