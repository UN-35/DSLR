"""Tests for the final feature-selection policy."""

from __future__ import annotations

import hashlib
import math
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
sys.path.insert(0, str(SRC_ROOT))

from dslr import (  # noqa: E402
    FeatureExclusion,
    FeatureSelectionDecision,
    FeatureSelectionError,
    HOMOGENEITY_EXCLUSION_THRESHOLD,
    LOW_HOUSE_DISCRIMINATION,
    REDUNDANCY_ABSOLUTE_CORRELATION_THRESHOLD,
    REDUNDANT_FEATURE,
    derive_model_feature_selection,
    load_csv,
    selected_model_features,
    validate_feature_selection,
    validate_selection_thresholds,
)


REAL_CANDIDATES = (
    "Arithmancy",
    "Astronomy",
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Care of Magical Creatures",
    "Charms",
    "Flying",
)

REAL_SELECTED = (
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestThresholdValidation(unittest.TestCase):
    def test_approved_thresholds_are_exact(self):
        self.assertEqual(HOMOGENEITY_EXCLUSION_THRESHOLD, 0.10)
        self.assertEqual(REDUNDANCY_ABSOLUTE_CORRELATION_THRESHOLD, 0.999999)
        validate_selection_thresholds()

    def test_invalid_thresholds_fail(self):
        invalid_values = [-0.01, 1.01, True, False, "0.5", float("nan"), float("inf"), float("-inf")]
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(FeatureSelectionError):
                    validate_selection_thresholds(value, 0.5)
                with self.assertRaises(FeatureSelectionError):
                    validate_selection_thresholds(0.5, value)


class TestDecisionBehavior(unittest.TestCase):
    def test_fixture_applies_homogeneity_before_redundancy(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        decision = derive_model_feature_selection(dataset)
        self.assertEqual(decision.candidates, ("Useful A", "Useful B", "Homogeneous", "Redundant A"))
        self.assertEqual(decision.selected, ("Useful A", "Useful B"))
        self.assertEqual(decision.excluded[0].feature, "Homogeneous")
        self.assertEqual(decision.excluded[0].reason, LOW_HOUSE_DISCRIMINATION)
        self.assertAlmostEqual(decision.excluded[0].evidence_value, 0.0)
        self.assertEqual(decision.excluded[1].feature, "Redundant A")
        self.assertEqual(decision.excluded[1].reason, REDUNDANT_FEATURE)
        self.assertEqual(decision.excluded[1].related_feature, "Useful A")
        self.assertAlmostEqual(decision.excluded[1].evidence_value, 1.0)

    def test_source_order_determinism_and_frozen_result(self):
        dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        before_headers = list(dataset.headers)
        first = derive_model_feature_selection(dataset)
        second = derive_model_feature_selection(dataset)
        self.assertEqual(first, second)
        self.assertEqual(dataset.headers, before_headers)
        with self.assertRaises(FrozenInstanceError):
            first.selected = ()

    def test_threshold_boundaries(self):
        homogeneous = derive_model_feature_selection(
            load_csv(FIXTURES / "pair_plot_homogeneous_features.csv")
        )
        self.assertEqual(homogeneous.excluded[0].reason, LOW_HOUSE_DISCRIMINATION)
        self.assertAlmostEqual(homogeneous.excluded[0].evidence_value, 0.0)

        redundant = derive_model_feature_selection(
            load_csv(FIXTURES / "pair_plot_redundant_features.csv")
        )
        self.assertEqual(redundant.selected, ("Earlier", "Other"))
        self.assertEqual(redundant.excluded[0].feature, "Later")
        self.assertEqual(redundant.excluded[0].related_feature, "Earlier")

    def test_selected_model_features_returns_tuple(self):
        selected = selected_model_features(load_csv(FIXTURES / "pair_plot_known_selection.csv"))
        self.assertEqual(selected, ("Useful A", "Useful B"))
        self.assertIsInstance(selected, tuple)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.dataset = load_csv(FIXTURES / "pair_plot_known_selection.csv")
        self.good = derive_model_feature_selection(self.dataset)

    def test_valid_decision_accepts(self):
        validate_feature_selection(self.dataset, self.good)

    def test_broken_contracts_fail(self):
        cases = [
            FeatureSelectionDecision(("Useful A", "Useful A"), ("Useful A",), (), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A", "Useful B"), ("Useful A", "Useful A"), (), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A",), ("Unknown",), (), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A",), ("Useful A",), (FeatureExclusion("Useful A", LOW_HOUSE_DISCRIMINATION, 0.0),), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A",), ("Useful A",), (FeatureExclusion("Unknown", LOW_HOUSE_DISCRIMINATION, 0.0),), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A", "Useful B"), ("Useful B", "Useful A"), (), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A",), (), (FeatureExclusion("Useful A", LOW_HOUSE_DISCRIMINATION, 0.0),), 0.1, 0.9),
            FeatureSelectionDecision(("First Name",), ("First Name",), (), 0.1, 0.9),
            FeatureSelectionDecision(("Useful A",), ("Useful A",), (FeatureExclusion("Useful A", "bad", 0.0),), 0.1, 0.9),
        ]
        for decision in cases:
            with self.subTest(decision=decision):
                with self.assertRaises(FeatureSelectionError):
                    validate_feature_selection(self.dataset, decision)

    def test_missing_selected_dataset_column_fails(self):
        decision = FeatureSelectionDecision(("Missing",), ("Missing",), (), 0.1, 0.9)
        with self.assertRaises(FeatureSelectionError):
            validate_feature_selection(self.dataset, decision)


class TestRealDslrDecision(unittest.TestCase):
    def test_real_decision_matches_approved_contract(self):
        dataset = load_csv(REPO_ROOT / "data" / "dataset_train.csv")
        decision = derive_model_feature_selection(dataset)
        self.assertEqual(decision.candidates, REAL_CANDIDATES)
        self.assertEqual(decision.selected, REAL_SELECTED)
        self.assertEqual(len(decision.selected), 10)

        exclusions = {item.feature: item for item in decision.excluded}
        self.assertEqual(set(exclusions), {"Care of Magical Creatures", "Arithmancy", "Defense Against the Dark Arts"})
        self.assertEqual(exclusions["Care of Magical Creatures"].reason, LOW_HOUSE_DISCRIMINATION)
        self.assertAlmostEqual(exclusions["Care of Magical Creatures"].evidence_value, 0.06356550894919492)
        self.assertEqual(exclusions["Arithmancy"].reason, LOW_HOUSE_DISCRIMINATION)
        self.assertAlmostEqual(exclusions["Arithmancy"].evidence_value, 0.06946663894999101)
        self.assertEqual(exclusions["Defense Against the Dark Arts"].reason, REDUNDANT_FEATURE)
        self.assertEqual(exclusions["Defense Against the Dark Arts"].related_feature, "Astronomy")
        self.assertAlmostEqual(exclusions["Defense Against the Dark Arts"].evidence_value, 1.0)

    def test_dataset_test_cannot_derive_decision_and_inputs_are_read_only(self):
        before = sha256(REPO_ROOT / "data" / "dataset_train.csv")
        with self.assertRaises(Exception):
            derive_model_feature_selection(load_csv(REPO_ROOT / "data" / "dataset_test.csv"))
        self.assertEqual(before, sha256(REPO_ROOT / "data" / "dataset_train.csv"))


if __name__ == "__main__":
    unittest.main()
