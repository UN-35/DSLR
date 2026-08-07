"""Tests for the custom DSLR exception hierarchy."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dslr import (  # noqa: E402
    DescribeError,
    DSLRError,
    DatasetError,
    DatasetFormatError,
    DatasetNotFoundError,
    FeatureSelectionError,
    MissingColumnError,
    ModelError,
    ModelFormatError,
    ModelIOError,
    LogisticRegressionError,
    OneVsRestError,
    OneVsRestStateError,
    OptimizationError,
    PairPlotError,
    HistogramError,
    PlottingDependencyError,
    PredictionError,
    PreprocessingError,
    PreprocessingStateError,
    StatisticsError,
    TrainingConfigurationError,
    ValidationError,
    VisualizationError,
    ZeroVarianceFeatureError,
)


class TestErrorImports(unittest.TestCase):
    def test_every_custom_exception_imports(self):
        exceptions = [
            DSLRError,
            DescribeError,
            DatasetError,
            DatasetNotFoundError,
            DatasetFormatError,
            MissingColumnError,
            ModelError,
            ModelFormatError,
            ModelIOError,
            PredictionError,
            LogisticRegressionError,
            TrainingConfigurationError,
            OptimizationError,
            OneVsRestError,
            OneVsRestStateError,
            HistogramError,
            FeatureSelectionError,
            PairPlotError,
            VisualizationError,
            PlottingDependencyError,
            PreprocessingError,
            ZeroVarianceFeatureError,
            PreprocessingStateError,
            StatisticsError,
            ValidationError,
        ]
        for error_type in exceptions:
            self.assertTrue(issubclass(error_type, Exception))


class TestErrorHierarchy(unittest.TestCase):
    def test_dataset_errors_derive_from_dataset_error(self):
        self.assertTrue(issubclass(DatasetNotFoundError, DatasetError))
        self.assertTrue(issubclass(DatasetFormatError, DatasetError))
        self.assertTrue(issubclass(MissingColumnError, DatasetError))
        self.assertTrue(issubclass(DatasetError, DSLRError))

    def test_model_errors_derive_from_model_error(self):
        self.assertTrue(issubclass(ModelFormatError, ModelError))
        self.assertTrue(issubclass(ModelIOError, ModelError))
        self.assertTrue(issubclass(PredictionError, ModelError))
        self.assertTrue(issubclass(ValidationError, ModelError))
        self.assertTrue(issubclass(LogisticRegressionError, ModelError))
        self.assertTrue(issubclass(TrainingConfigurationError, LogisticRegressionError))
        self.assertTrue(issubclass(OptimizationError, LogisticRegressionError))
        self.assertTrue(issubclass(OneVsRestError, ModelError))
        self.assertTrue(issubclass(OneVsRestStateError, OneVsRestError))
        self.assertTrue(issubclass(ModelError, DSLRError))

    def test_statistics_error_derives_from_dslr_error(self):
        self.assertTrue(issubclass(StatisticsError, DSLRError))

    def test_describe_error_derives_from_dslr_error(self):
        self.assertTrue(issubclass(DescribeError, DSLRError))

    def test_histogram_error_derives_from_dslr_error(self):
        self.assertTrue(issubclass(HistogramError, DSLRError))

    def test_visualization_errors_derive_from_dslr_error(self):
        self.assertTrue(issubclass(VisualizationError, DSLRError))
        self.assertTrue(issubclass(PairPlotError, VisualizationError))
        self.assertTrue(issubclass(PlottingDependencyError, VisualizationError))

    def test_feature_selection_error_derives_from_dslr_error(self):
        self.assertTrue(issubclass(FeatureSelectionError, DSLRError))

    def test_preprocessing_errors_derive_from_dslr_error(self):
        self.assertTrue(issubclass(PreprocessingError, DSLRError))
        self.assertTrue(issubclass(ZeroVarianceFeatureError, PreprocessingError))
        self.assertTrue(issubclass(PreprocessingStateError, PreprocessingError))

    def test_messages_are_preserved_when_caught_as_dslr_error(self):
        for error_type in [
            DSLRError,
            DescribeError,
            DatasetError,
            DatasetNotFoundError,
            DatasetFormatError,
            MissingColumnError,
            ModelError,
            ModelFormatError,
            ModelIOError,
            PredictionError,
            LogisticRegressionError,
            TrainingConfigurationError,
            OptimizationError,
            OneVsRestError,
            OneVsRestStateError,
            HistogramError,
            FeatureSelectionError,
            PairPlotError,
            VisualizationError,
            PlottingDependencyError,
            PreprocessingError,
            ZeroVarianceFeatureError,
            PreprocessingStateError,
            StatisticsError,
            ValidationError,
        ]:
            with self.subTest(error_type=error_type.__name__):
                try:
                    raise error_type("clear message")
                except DSLRError as exc:
                    self.assertEqual(str(exc), "clear message")
