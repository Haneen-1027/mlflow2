"""Tests for incremental span export in MlflowV3SpanExporter.

Tests cover:
- Span name deduplication when spans with the same name finish in different orders
- Searching traces based on span properties after incremental export
- Incremental span logging when async export is enabled
- Graceful handling of stores that don't implement log_spans
- Race condition: start_trace called after log_spans already created the trace
- Thread safety for concurrent span processing
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from mlflow.entities import LiveSpan
from mlflow.tracing.export.mlflow_v3 import MlflowV3SpanExporter
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import encode_span_id, generate_trace_id_v3

from tests.tracing.helper import create_mock_otel_span, create_test_trace_info

_EXPERIMENT_ID = "test-experiment-id"

_STORE_PATCH_TARGET = "mlflow.tracing.export.mlflow_v3.TracingClient.store"


def _mock_store_patch(mock_store):
    """Return a mock.patch context for TracingClient.store property."""
    return mock.patch(
        _STORE_PATCH_TARGET,
        new_callable=mock.PropertyMock,
        return_value=mock_store,
    )


def _setup_trace(trace_id_int, experiment_id=_EXPERIMENT_ID):
    """Create and register a trace, returning (otel_trace_id, mlflow_trace_id)."""
    root_span = create_mock_otel_span(trace_id=trace_id_int, span_id=1, parent_id=None, name="root")
    mlflow_trace_id = generate_trace_id_v3(root_span)
    trace_info = create_test_trace_info(mlflow_trace_id, experiment_id)
    manager = InMemoryTraceManager.get_instance()
    manager.register_trace(trace_id_int, trace_info)
    return trace_id_int, mlflow_trace_id


def _register_span(otel_trace_id, span_id, parent_id, mlflow_trace_id, name="test_span"):
    """Create, register, and return a LiveSpan with its OTel span."""
    otel_span = create_mock_otel_span(
        trace_id=otel_trace_id,
        span_id=span_id,
        parent_id=parent_id,
        name=name,
    )
    live_span = LiveSpan(otel_span, mlflow_trace_id)
    InMemoryTraceManager.get_instance().register_span(live_span)
    return otel_span, live_span


# ============================================================================
# Tests for incremental span name deduplication
# ============================================================================


class TestIncrementalDeduplication:
    """Tests for span name deduplication when spans finish in different orders."""

    def test_unique_names_not_modified(self):
        """Spans with unique names should not be renamed."""
        otel_trace_id, mlflow_trace_id = _setup_trace(100)
        manager = InMemoryTraceManager.get_instance()

        _register_span(otel_trace_id, 10, 1, mlflow_trace_id, name="alpha")
        _register_span(otel_trace_id, 11, 1, mlflow_trace_id, name="beta")
        _register_span(otel_trace_id, 12, 1, mlflow_trace_id, name="gamma")

        _, spans1 = manager.get_span_for_export(otel_trace_id, encode_span_id(10))
        _, spans2 = manager.get_span_for_export(otel_trace_id, encode_span_id(11))
        _, spans3 = manager.get_span_for_export(otel_trace_id, encode_span_id(12))

        assert len(spans1) == 1
        assert spans1[0].name == "alpha"
        assert len(spans2) == 1
        assert spans2[0].name == "beta"
        assert len(spans3) == 1
        assert spans3[0].name == "gamma"

    def test_two_duplicate_names_renamed(self):
        """When second span with same name arrives, both get renamed."""
        otel_trace_id, mlflow_trace_id = _setup_trace(101)
        manager = InMemoryTraceManager.get_instance()

        _register_span(otel_trace_id, 10, 1, mlflow_trace_id, name="predict")
        _register_span(otel_trace_id, 11, 1, mlflow_trace_id, name="predict")

        # First span: name stays as "predict" (no duplicate yet)
        _, spans1 = manager.get_span_for_export(otel_trace_id, encode_span_id(10))
        assert len(spans1) == 1
        assert spans1[0].name == "predict"

        # Second span: both get renamed. Returns 2 spans
        # (retroactive rename + current)
        _, spans2 = manager.get_span_for_export(otel_trace_id, encode_span_id(11))
        assert len(spans2) == 2
        # First is the retroactively renamed original span
        assert spans2[0].name == "predict_1"
        # Second is the new span
        assert spans2[1].name == "predict_2"

    def test_three_duplicate_names(self):
        """Third span with same name just gets the next index."""
        otel_trace_id, mlflow_trace_id = _setup_trace(102)
        manager = InMemoryTraceManager.get_instance()

        _register_span(otel_trace_id, 10, 1, mlflow_trace_id, name="llm_call")
        _register_span(otel_trace_id, 11, 1, mlflow_trace_id, name="llm_call")
        _register_span(otel_trace_id, 12, 1, mlflow_trace_id, name="llm_call")

        _, spans1 = manager.get_span_for_export(otel_trace_id, encode_span_id(10))
        assert len(spans1) == 1
        assert spans1[0].name == "llm_call"

        _, spans2 = manager.get_span_for_export(otel_trace_id, encode_span_id(11))
        assert len(spans2) == 2
        assert spans2[0].name == "llm_call_1"
        assert spans2[1].name == "llm_call_2"

        # Third span: only 1 span returned (no retroactive rename needed)
        _, spans3 = manager.get_span_for_export(otel_trace_id, encode_span_id(12))
        assert len(spans3) == 1
        assert spans3[0].name == "llm_call_3"

    def test_mixed_unique_and_duplicate_names(self):
        """Interleaved unique and duplicate names work correctly."""
        otel_trace_id, mlflow_trace_id = _setup_trace(103)
        manager = InMemoryTraceManager.get_instance()

        _register_span(otel_trace_id, 10, 1, mlflow_trace_id, name="retriever")
        _register_span(otel_trace_id, 11, 1, mlflow_trace_id, name="llm")
        _register_span(otel_trace_id, 12, 1, mlflow_trace_id, name="retriever")
        _register_span(otel_trace_id, 13, 1, mlflow_trace_id, name="format")
        _register_span(otel_trace_id, 14, 1, mlflow_trace_id, name="llm")

        # First "retriever" -- unique so far
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(10))
        assert [s.name for s in spans] == ["retriever"]

        # First "llm" -- unique so far
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(11))
        assert [s.name for s in spans] == ["llm"]

        # Second "retriever" -- triggers retroactive rename
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(12))
        assert [s.name for s in spans] == ["retriever_1", "retriever_2"]

        # "format" -- unique
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(13))
        assert [s.name for s in spans] == ["format"]

        # Second "llm" -- triggers retroactive rename
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(14))
        assert [s.name for s in spans] == ["llm_1", "llm_2"]

    def test_retroactive_rename_only_for_previously_exported_spans(self):
        """Retroactive rename is included only for already-exported spans."""
        otel_trace_id, mlflow_trace_id = _setup_trace(104)
        manager = InMemoryTraceManager.get_instance()

        _register_span(otel_trace_id, 10, 1, mlflow_trace_id, name="dup")
        _register_span(otel_trace_id, 11, 1, mlflow_trace_id, name="dup")

        # Export the second span FIRST (before the first was ever exported).
        # This is the first call to deduplicate for "dup", so no rename yet.
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(11))
        assert len(spans) == 1
        assert spans[0].name == "dup"

        # Now export span 10. This is the second "dup", triggering dedup.
        # Span 11 was previously exported, so it appears in the list.
        _, spans = manager.get_span_for_export(otel_trace_id, encode_span_id(10))
        assert len(spans) == 2
        assert spans[0].name == "dup_1"  # retroactively renamed span 11
        assert spans[1].name == "dup_2"  # current span 10


# ============================================================================
# Tests for searching traces based on span properties
# ============================================================================


class TestSpanExportWithStore:
    """Tests that spans are correctly forwarded to store.log_spans."""

    def test_non_root_span_calls_log_spans(self):
        """Non-root spans should call store.log_spans with correct experiment_id."""
        otel_trace_id, mlflow_trace_id = _setup_trace(200, experiment_id="exp-42")

        child_otel, _ = _register_span(otel_trace_id, 20, 1, mlflow_trace_id, name="child_span")

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            exporter.export([child_otel])

        mock_store.log_spans.assert_called_once()
        call_args = mock_store.log_spans.call_args
        assert call_args[0][0] == "exp-42"
        spans = call_args[0][1]
        assert len(spans) == 1
        assert spans[0].name == "child_span"

    def test_root_span_does_not_call_log_spans(self):
        """Root spans follow the full trace export path, not log_spans."""
        otel_trace_id, mlflow_trace_id = _setup_trace(201)
        root_otel = create_mock_otel_span(
            trace_id=otel_trace_id, span_id=1, parent_id=None, name="root"
        )
        root_live = LiveSpan(root_otel, mlflow_trace_id)
        InMemoryTraceManager.get_instance().register_span(root_live)

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with (
            _mock_store_patch(mock_store),
            mock.patch.object(
                exporter._client,
                "start_trace",
                return_value=mock.MagicMock(),
            ),
            mock.patch.object(exporter._client, "_upload_trace_data"),
        ):
            exporter.export([root_otel])

        mock_store.log_spans.assert_not_called()

    def test_multiple_non_root_spans_each_call_log_spans(self):
        """Each non-root span triggers its own log_spans call."""
        otel_trace_id, mlflow_trace_id = _setup_trace(202)

        child1_otel, _ = _register_span(otel_trace_id, 20, 1, mlflow_trace_id, name="step_a")
        child2_otel, _ = _register_span(otel_trace_id, 21, 1, mlflow_trace_id, name="step_b")

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            exporter.export([child1_otel])
            exporter.export([child2_otel])

        assert mock_store.log_spans.call_count == 2

    def test_span_dedup_reflected_in_log_spans_call(self):
        """Dedup with retroactive rename sends both spans to log_spans."""
        otel_trace_id, mlflow_trace_id = _setup_trace(203)

        child1_otel, _ = _register_span(otel_trace_id, 20, 1, mlflow_trace_id, name="embed")
        child2_otel, _ = _register_span(otel_trace_id, 21, 1, mlflow_trace_id, name="embed")

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            # Export first span -- name is "embed"
            exporter.export([child1_otel])
            first_call_spans = mock_store.log_spans.call_args_list[0][0][1]
            assert len(first_call_spans) == 1
            assert first_call_spans[0].name == "embed"

            # Export second span -- retroactive rename triggers 2 spans
            exporter.export([child2_otel])
            second_call_spans = mock_store.log_spans.call_args_list[1][0][1]
            assert len(second_call_spans) == 2
            assert second_call_spans[0].name == "embed_1"
            assert second_call_spans[1].name == "embed_2"


# ============================================================================
# Tests for stores that don't implement log_spans
# ============================================================================


class TestLogSpansUnsupportedStore:
    """Tests for graceful handling of stores without log_spans."""

    def test_not_implemented_error_disables_incremental_export(self):
        """NotImplementedError from log_spans disables future attempts."""
        otel_trace_id, mlflow_trace_id = _setup_trace(300)

        child1_otel, _ = _register_span(otel_trace_id, 30, 1, mlflow_trace_id, name="a")
        child2_otel, _ = _register_span(otel_trace_id, 31, 1, mlflow_trace_id, name="b")

        mock_store = mock.MagicMock()
        mock_store.log_spans.side_effect = NotImplementedError("not supported")

        exporter = MlflowV3SpanExporter()
        assert exporter._log_spans_supported is True

        with _mock_store_patch(mock_store):
            exporter.export([child1_otel])

        # After first failure, log_spans should be disabled
        assert exporter._log_spans_supported is False
        assert exporter._log_spans_warning_logged is True

        with _mock_store_patch(mock_store):
            exporter.export([child2_otel])

        # log_spans should not be called again
        assert mock_store.log_spans.call_count == 1

    def test_warning_logged_only_once(self):
        """The info message should only be logged once."""
        otel_trace_id, mlflow_trace_id = _setup_trace(301)

        child1_otel, _ = _register_span(otel_trace_id, 30, 1, mlflow_trace_id, name="a")
        child2_otel, _ = _register_span(otel_trace_id, 31, 1, mlflow_trace_id, name="b")

        mock_store = mock.MagicMock()
        mock_store.log_spans.side_effect = NotImplementedError

        exporter = MlflowV3SpanExporter()

        with (
            _mock_store_patch(mock_store),
            mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
        ):
            exporter.export([child1_otel])
            exporter.export([child2_otel])

        info_calls = [call[0][0] for call in mock_logger.info.call_args_list]
        matching = [msg for msg in info_calls if "does not support" in msg]
        assert len(matching) == 1

    def test_other_exceptions_do_not_disable_log_spans(self):
        """Non-NotImplementedError should not disable future attempts."""
        otel_trace_id, mlflow_trace_id = _setup_trace(302)

        child1_otel, _ = _register_span(otel_trace_id, 30, 1, mlflow_trace_id, name="a")
        child2_otel, _ = _register_span(otel_trace_id, 31, 1, mlflow_trace_id, name="b")

        mock_store = mock.MagicMock()
        mock_store.log_spans.side_effect = RuntimeError("transient error")

        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            exporter.export([child1_otel])
            exporter.export([child2_otel])

        # log_spans should still be attempted on the second call
        assert exporter._log_spans_supported is True
        assert mock_store.log_spans.call_count == 2


# ============================================================================
# Tests for race condition: start_trace after log_spans created the trace
# ============================================================================


class TestStartTraceRaceCondition:
    """Tests for log_spans creating the trace before start_trace."""

    def test_start_trace_failure_suppressed_when_log_spans_supported(self):
        """When log_spans is supported, start_trace failure is suppressed."""
        otel_trace_id, mlflow_trace_id = _setup_trace(400)
        root_otel = create_mock_otel_span(
            trace_id=otel_trace_id, span_id=1, parent_id=None, name="root"
        )
        root_live = LiveSpan(root_otel, mlflow_trace_id)
        InMemoryTraceManager.get_instance().register_span(root_live)

        exporter = MlflowV3SpanExporter()
        # Default: _log_spans_supported=True

        with (
            mock.patch.object(
                exporter._client,
                "start_trace",
                side_effect=Exception("ALREADY_EXISTS"),
            ),
            mock.patch.object(exporter._client, "_upload_trace_data") as mock_upload,
            mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
        ):
            exporter.export([root_otel])

        # Upload should still be called with original trace info
        mock_upload.assert_called_once()
        # Should NOT log a warning (only a debug message)
        warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
        assert not any("ALREADY_EXISTS" in msg for msg in warning_calls)

    def test_start_trace_failure_propagated_when_log_spans_unsupported(self):
        """When log_spans is NOT supported, start_trace failure propagates."""
        otel_trace_id, mlflow_trace_id = _setup_trace(401)
        root_otel = create_mock_otel_span(
            trace_id=otel_trace_id, span_id=1, parent_id=None, name="root"
        )
        root_live = LiveSpan(root_otel, mlflow_trace_id)
        InMemoryTraceManager.get_instance().register_span(root_live)

        exporter = MlflowV3SpanExporter()
        exporter._log_spans_supported = False

        with (
            mock.patch.object(
                exporter._client,
                "start_trace",
                side_effect=Exception("auth failed"),
            ),
            mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
        ):
            exporter.export([root_otel])

        warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
        assert any("auth failed" in msg for msg in warning_calls)


# ============================================================================
# Tests for async export behavior
# ============================================================================


class TestIncrementalExportAsync:
    """Tests for incremental span logging with async export enabled."""

    def test_non_root_spans_exported_synchronously_even_when_async(self, monkeypatch):
        """Non-root spans use log_spans synchronously even when async is on."""
        monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
        monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "True")

        otel_trace_id, mlflow_trace_id = _setup_trace(500)
        child_otel, _ = _register_span(otel_trace_id, 50, 1, mlflow_trace_id, name="child")

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            exporter.export([child_otel])

        # log_spans should be called directly (synchronously)
        mock_store.log_spans.assert_called_once()

    def test_root_span_uses_async_queue_when_enabled(self, monkeypatch):
        """Root span trace export should use async queue when enabled."""
        monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
        monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "True")

        otel_trace_id, mlflow_trace_id = _setup_trace(501)
        root_otel = create_mock_otel_span(
            trace_id=otel_trace_id, span_id=1, parent_id=None, name="root"
        )
        root_live = LiveSpan(root_otel, mlflow_trace_id)
        InMemoryTraceManager.get_instance().register_span(root_live)

        exporter = MlflowV3SpanExporter()

        with mock.patch.object(exporter, "_async_queue") as mock_queue:
            exporter.export([root_otel])

        mock_queue.put.assert_called_once()

    def test_mixed_root_and_non_root_in_single_export(self, monkeypatch):
        """Export with both root and non-root spans handles each correctly."""
        monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
        monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "True")

        # Set up two separate traces to avoid conflicts
        otel_trace_id_1, mlflow_trace_id_1 = _setup_trace(502)
        otel_trace_id_2, mlflow_trace_id_2 = _setup_trace(503)

        # Child span for trace 1
        child_otel, _ = _register_span(otel_trace_id_1, 50, 1, mlflow_trace_id_1, name="child")

        # Root span for trace 2
        root_otel = create_mock_otel_span(
            trace_id=otel_trace_id_2,
            span_id=1,
            parent_id=None,
            name="root",
        )
        root_live = LiveSpan(root_otel, mlflow_trace_id_2)
        InMemoryTraceManager.get_instance().register_span(root_live)

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with (
            _mock_store_patch(mock_store),
            mock.patch.object(exporter, "_async_queue") as mock_queue,
        ):
            exporter.export([child_otel, root_otel])

        # Non-root should call log_spans synchronously
        mock_store.log_spans.assert_called_once()
        # Root should be queued for async export
        mock_queue.put.assert_called_once()


# ============================================================================
# Tests for thread safety
# ============================================================================


class TestThreadSafety:
    """Tests for concurrent span processing safety."""

    def test_concurrent_span_exports_from_same_trace(self):
        """Concurrent exports should not corrupt dedup state."""
        otel_trace_id, mlflow_trace_id = _setup_trace(600)

        # 3 groups of 4 duplicates + 2 unique = 14 spans
        span_names = ["group_a"] * 4 + ["group_b"] * 4 + ["group_c"] * 4 + ["unique_1", "unique_2"]
        otel_spans = []
        for i, name in enumerate(span_names):
            otel_span, _ = _register_span(otel_trace_id, 60 + i, 1, mlflow_trace_id, name=name)
            otel_spans.append(otel_span)

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        exported_spans = []
        lock = threading.Lock()

        def capture_log_spans(experiment_id, spans):
            with lock:
                exported_spans.extend(spans)

        mock_store.log_spans.side_effect = capture_log_spans

        # Export all spans concurrently from different threads
        with _mock_store_patch(mock_store):
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(exporter.export, [s]) for s in otel_spans]
                for f in futures:
                    f.result()

        # Deduplicate by span_id since retroactive renames may
        # re-export a span that was previously exported
        seen = {}
        for s in exported_spans:
            seen[s.span_id] = s.name

        all_names = sorted(seen.values())

        # Each unique name should appear exactly once
        assert all_names.count("unique_1") == 1
        assert all_names.count("unique_2") == 1

        # Each group should have _1, _2, _3, _4 suffixed versions
        for group in ["group_a", "group_b", "group_c"]:
            group_names = sorted(n for n in all_names if n.startswith(group))
            assert group_names == [
                f"{group}_1",
                f"{group}_2",
                f"{group}_3",
                f"{group}_4",
            ], f"Expected 4 names for {group}, got {group_names}"

    def test_concurrent_exports_do_not_lose_spans(self):
        """All spans should be exported even under concurrent access."""
        otel_trace_id, mlflow_trace_id = _setup_trace(601)

        num_spans = 50
        otel_spans = []
        for i in range(num_spans):
            otel_span, _ = _register_span(
                otel_trace_id,
                60 + i,
                1,
                mlflow_trace_id,
                name=f"span_{i}",
            )
            otel_spans.append(otel_span)

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = [executor.submit(exporter.export, [s]) for s in otel_spans]
                for f in futures:
                    f.result()

        # Each span triggers exactly one log_spans call (all unique names)
        assert mock_store.log_spans.call_count == num_spans

    def test_get_span_for_export_returns_none_for_unknown_trace(self):
        """get_span_for_export should return None for unknown traces."""
        manager = InMemoryTraceManager.get_instance()
        exp_id, spans = manager.get_span_for_export(999999, "nonexistent")
        assert exp_id is None
        assert spans is None

    def test_get_span_for_export_returns_none_for_unknown_span(self):
        """get_span_for_export should return None for unknown span_id."""
        otel_trace_id, _ = _setup_trace(602)
        manager = InMemoryTraceManager.get_instance()
        exp_id, spans = manager.get_span_for_export(otel_trace_id, "nonexistent")
        assert exp_id is None
        assert spans is None

    def test_export_span_with_missing_trace_does_not_error(self):
        """Exporting a span whose trace is not in memory should not raise."""
        unknown_otel_span = create_mock_otel_span(
            trace_id=888888, span_id=99, parent_id=1, name="orphan"
        )

        mock_store = mock.MagicMock()
        exporter = MlflowV3SpanExporter()

        with _mock_store_patch(mock_store):
            # Should not raise
            exporter.export([unknown_otel_span])

        # log_spans should not be called since trace was not found
        mock_store.log_spans.assert_not_called()
