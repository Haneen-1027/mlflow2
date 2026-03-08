import logging
import threading
from typing import Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter

from mlflow.entities.model_registry import PromptVersion
from mlflow.entities.trace import Trace
from mlflow.environment_variables import (
    MLFLOW_ENABLE_ASYNC_TRACE_LOGGING,
)
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import TraceTagKey
from mlflow.tracing.display import get_display_handler
from mlflow.tracing.export.async_export_queue import AsyncTraceExportQueue, Task
from mlflow.tracing.export.utils import try_link_prompts_to_trace
from mlflow.tracing.fluent import _EVAL_REQUEST_ID_TO_TRACE_ID, _set_last_active_trace_id
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import (
    add_size_stats_to_trace_metadata,
    encode_span_id,
    maybe_get_request_id,
)
from mlflow.utils.databricks_utils import is_in_databricks_notebook
from mlflow.utils.uri import is_databricks_uri

_logger = logging.getLogger(__name__)


class MlflowV3SpanExporter(SpanExporter):
    """
    An exporter implementation that logs the traces to MLflow Tracking Server
    using the V3 trace schema and API.
    """

    def __init__(self, tracking_uri: str | None = None):
        self._client = TracingClient(tracking_uri)
        self._is_async_enabled = self._should_enable_async_logging()
        if self._is_async_enabled:
            self._async_queue = AsyncTraceExportQueue()

        # Display handler is no-op when running outside of notebooks.
        self._display_handler = get_display_handler()

        # Track whether the store supports log_spans. Starts as True (optimistic)
        # and is set to False on the first NotImplementedError. Once False, we
        # stop attempting incremental export to avoid repeated warnings.
        self._log_spans_supported = True
        self._log_spans_warning_logged = False
        self._log_spans_lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]):
        """
        Export the spans to the destination.

        Non-root spans are exported incrementally via store.log_spans() as they
        complete. Root spans trigger full trace export (including all spans) via
        start_trace + upload_trace_data.

        Args:
            spans: A sequence of OpenTelemetry ReadableSpan objects passed from
                a span processor.
        """
        for span in spans:
            if span._parent is not None:
                self._export_span(span)
                continue

            # Root span: full trace export (existing behavior)
            manager_trace = InMemoryTraceManager.get_instance().pop_trace(span.context.trace_id)
            if manager_trace is None:
                _logger.debug(f"Trace for span {span} not found. Skipping export.")
                continue

            trace = manager_trace.trace
            _set_last_active_trace_id(trace.info.request_id)

            # Store mapping from eval request ID to trace ID so that the evaluation
            # harness can access to the trace using mlflow.get_trace(eval_request_id)
            if eval_request_id := trace.info.tags.get(TraceTagKey.EVAL_REQUEST_ID):
                _EVAL_REQUEST_ID_TO_TRACE_ID[eval_request_id] = trace.info.trace_id

            if not maybe_get_request_id(is_evaluate=True):
                self._display_handler.display_traces([trace])

            if self._should_log_async():
                self._async_queue.put(
                    task=Task(
                        handler=self._log_trace,
                        args=(trace, manager_trace.prompts),
                        error_msg="Failed to log trace to the trace server.",
                    )
                )
            else:
                self._log_trace(trace, prompts=manager_trace.prompts)

    def _export_span(self, span: ReadableSpan):
        """
        Export a non-root span incrementally via store.log_spans().

        Looks up the trace in InMemoryTraceManager (without removing it),
        applies incremental name deduplication, and calls store.log_spans()
        with the span grouped by experiment_id.
        """
        if not self._log_spans_supported:
            return

        otel_trace_id = span.context.trace_id
        span_id = encode_span_id(span.context.span_id)

        manager = InMemoryTraceManager.get_instance()
        experiment_id, spans_to_export = manager.get_span_for_export(otel_trace_id, span_id)

        if experiment_id is None or spans_to_export is None:
            _logger.debug(
                f"Trace for span {span_id} not found in memory. "
                "The trace may have timed out. Skipping incremental export."
            )
            return

        self._log_spans(experiment_id, spans_to_export)

    def _log_spans(self, experiment_id: str, spans):
        """
        Log spans to the store via store.log_spans().

        Handles stores that don't implement log_spans() by catching
        NotImplementedError and disabling future attempts.
        """
        try:
            self._client.store.log_spans(experiment_id, spans)
        except NotImplementedError:
            with self._log_spans_lock:
                if not self._log_spans_warning_logged:
                    _logger.info(
                        "The tracking store does not support incremental span export "
                        "(log_spans). Spans will only be exported when the trace completes."
                    )
                    self._log_spans_warning_logged = True
                self._log_spans_supported = False
        except Exception as e:
            _logger.debug(f"Failed to log spans incrementally: {e}")

    def _log_trace(self, trace: Trace, prompts: Sequence[PromptVersion]):
        """
        Handles exporting a trace to MLflow using the V3 API and blob storage.
        Steps:
        1. Create the trace in MLflow (handles the case where log_spans already
           created the trace by catching the error and proceeding).
        2. Upload the trace data to blob storage using the returned trace info.
        """
        try:
            if trace:
                add_size_stats_to_trace_metadata(trace)
                returned_trace_info = self._start_trace_with_retry(trace.info)
                self._client._upload_trace_data(returned_trace_info, trace.data)
            else:
                _logger.warning("No trace or trace info provided, unable to export")
        except Exception as e:
            _logger.warning(f"Failed to send trace to MLflow backend: {e}")

        try:
            # Always run prompt linking asynchronously since (1) prompt linking API calls
            # would otherwise add latency to the export procedure and (2) prompt linking is not
            # critical for trace export (if the prompt fails to link, the user's workflow is
            # minorly affected), so we don't have to await successful linking
            try_link_prompts_to_trace(
                client=self._client,
                trace_id=trace.info.trace_id,
                prompts=prompts,
                synchronous=False,
            )
        except Exception as e:
            _logger.warning(f"Failed to link prompts to trace: {e}")

    def _start_trace_with_retry(self, trace_info):
        """
        Attempt to create the trace in the backend. If incremental span export
        (log_spans) already created the trace, start_trace may fail. In that case,
        fall back to using the original trace_info for the subsequent data upload.
        """
        try:
            return self._client.start_trace(trace_info)
        except Exception:
            if not self._log_spans_supported:
                # log_spans never ran, so this is a genuine failure.
                raise
            # log_spans may have already created this trace. Log at debug level
            # and proceed with the data upload using the original trace info.
            _logger.debug(
                "start_trace raised an exception for trace %s. This is expected "
                "if incremental span export (log_spans) already created the trace. "
                "Proceeding with trace data upload using the original trace info.",
                trace_info.trace_id,
            )
            return trace_info

    def _should_enable_async_logging(self):
        if (
            is_in_databricks_notebook()
            # NB: Not defaulting OSS backend to async logging for now to reduce blast radius.
            or not is_databricks_uri(self._client.tracking_uri)
        ):
            # NB: We don't turn on async logging in Databricks notebook by default
            # until we are confident that the async logging is working on the
            # offline workload on Databricks, to derisk the inclusion to the
            # standard image. When it is enabled explicitly via the env var, we
            # will respect that.
            return (
                MLFLOW_ENABLE_ASYNC_TRACE_LOGGING.get()
                if MLFLOW_ENABLE_ASYNC_TRACE_LOGGING.is_set()
                else False
            )

        return MLFLOW_ENABLE_ASYNC_TRACE_LOGGING.get()

    def _should_log_async(self):
        # During evaluate, the eval harness relies on the generated trace objects,
        # so we should not log traces asynchronously.
        if maybe_get_request_id(is_evaluate=True):
            return False

        return self._is_async_enabled
