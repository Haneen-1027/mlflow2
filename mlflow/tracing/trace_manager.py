from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generator, Sequence

from mlflow.entities import LiveSpan, Trace, TraceData, TraceInfo
from mlflow.entities.model_registry import PromptVersion
from mlflow.environment_variables import MLFLOW_TRACE_TIMEOUT_SECONDS
from mlflow.tracing.utils.timeout import get_trace_cache_with_timeout
from mlflow.tracing.utils.truncation import set_request_response_preview

if TYPE_CHECKING:
    from mlflow.entities.span import Span

_logger = logging.getLogger(__name__)


# Internal representation to keep the state of a trace.
# Dict[str, Span] is used instead of TraceData to allow access by span_id.
@dataclass
class _Trace:
    info: TraceInfo
    span_dict: dict[str, LiveSpan] = field(default_factory=dict)
    prompts: list[PromptVersion] = field(default_factory=list)
    # Tracks the count of each original span name for incremental deduplication.
    # Maps original_name -> next_index (starting at 1). Only names that appear
    # more than once get suffixes. Names that have appeared once so far are tracked
    # with a count of 1 but not yet renamed — they get renamed when a second span
    # with the same name arrives.
    _span_name_counts: dict[str, int] = field(default_factory=dict)
    # Set of span_ids that have already been exported incrementally.
    _exported_span_ids: set[str] = field(default_factory=set)

    def to_mlflow_trace(self) -> Trace:
        trace_data = TraceData()
        for span in self.span_dict.values():
            # Convert LiveSpan, mutable objects, into immutable Span objects before persisting.
            trace_data.spans.append(span.to_immutable_span())

        set_request_response_preview(self.info, trace_data)
        return Trace(self.info, trace_data)

    def get_root_span(self) -> LiveSpan | None:
        for span in self.span_dict.values():
            if span.parent_id is None:
                return span
        return None

    def deduplicate_span_name(self, span: LiveSpan) -> str | None:
        """
        Apply incremental span name deduplication for a single span.

        Returns the first span's span_id if renaming retroactively needed
        (i.e. when the second span with the same name arrives and the first
        one needs to be renamed from "name" to "name_1"), or None otherwise.
        """
        original_name = span.name
        count = self._span_name_counts.get(original_name)

        if count is None:
            # First span with this name — record it, no rename yet.
            self._span_name_counts[original_name] = 1
            return None
        elif count == 1:
            # Second span with this name — rename both.
            # The first span needs to be renamed to "name_1".
            first_span_id = None
            for s in self.span_dict.values():
                # Find the first span that still has the original un-suffixed name
                if s.span_id != span.span_id and s.name == original_name:
                    s._span._name = f"{original_name}_1"
                    first_span_id = s.span_id
                    break
            # Current span becomes "name_2"
            span._span._name = f"{original_name}_2"
            self._span_name_counts[original_name] = 3
            return first_span_id
        else:
            # Third+ span with this name — just append the next index.
            span._span._name = f"{original_name}_{count}"
            self._span_name_counts[original_name] = count + 1
            return None


@dataclass
class ManagerTrace:
    """
    Wrapper around a trace and its associated prompts.
    """

    trace: Trace
    prompts: Sequence[PromptVersion]


class InMemoryTraceManager:
    """
    Manage spans and traces created by the tracing system in memory.
    """

    _instance_lock = threading.Lock()
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = InMemoryTraceManager()
        return cls._instance

    def __init__(self):
        # In-memory cache to store trace_od -> _Trace mapping.
        self._traces = get_trace_cache_with_timeout()

        # Store mapping between OpenTelemetry trace ID and MLflow trace ID
        self._otel_id_to_mlflow_trace_id: dict[int, str] = {}
        self._lock = threading.Lock()  # Lock for _traces

    def register_trace(self, otel_trace_id: int, trace_info: TraceInfo):
        """
        Register a new trace info object to the in-memory trace registry.

        Args:
            otel_trace_id: The OpenTelemetry trace ID for the new trace.
            trace_info: The trace info object to be stored.
        """
        # Check for a new timeout setting whenever a new trace is created.
        self._check_timeout_update()
        with self._lock:
            self._traces[trace_info.trace_id] = _Trace(trace_info)
            self._otel_id_to_mlflow_trace_id[otel_trace_id] = trace_info.trace_id

    def register_span(self, span: LiveSpan):
        """
        Store the given span in the in-memory trace data.

        Args:
            span: The span to be stored.
        """
        if not isinstance(span, LiveSpan):
            _logger.debug(f"Invalid span object {type(span)} is passed. Skipping.")
            return

        with self._lock:
            trace_data_dict = self._traces[span.request_id].span_dict
            trace_data_dict[span.span_id] = span

    def register_prompt(self, trace_id: str, prompt: PromptVersion):
        """
        Register a prompt to link to the trace with the given trace ID.

        Args:
            trace_id: The ID of the trace to which the prompt belongs.
            prompt: The prompt version to be registered.
        """
        with self._lock:
            self._traces[trace_id].prompts.append(prompt)

    @contextlib.contextmanager
    def get_trace(self, trace_id: str) -> Generator[_Trace | None, None, None]:
        """
        Yield the trace info for the given trace ID..
        This is designed to be used as a context manager to ensure the trace info is accessed
        with the lock held.
        """
        with self._lock:
            yield self._traces.get(trace_id)

    def get_span_from_id(self, trace_id: str, span_id: str) -> LiveSpan | None:
        """
        Get a span object for the given trace_id and span_id.
        """
        with self._lock:
            trace = self._traces.get(trace_id)

        return trace.span_dict.get(span_id) if trace else None

    def get_root_span_id(self, trace_id) -> str | None:
        """
        Get the root span ID for the given trace ID.
        """
        with self._lock:
            trace = self._traces.get(trace_id)

        if trace:
            for span in trace.span_dict.values():
                if span.parent_id is None:
                    return span.span_id

        return None

    def get_mlflow_trace_id_from_otel_id(self, otel_trace_id: int) -> str | None:
        """
        Get the MLflow trace ID for the given OpenTelemetry trace ID.
        """
        return self._otel_id_to_mlflow_trace_id.get(otel_trace_id)

    def set_trace_metadata(self, trace_id: str, key: str, value: str):
        """
        Set the trace metadata for the given request ID.
        """
        with self.get_trace(trace_id) as trace:
            if trace:
                trace.info.trace_metadata[key] = value

    def get_span_for_export(
        self, otel_trace_id: int, span_id: str
    ) -> tuple[str | None, list["Span"] | None]:
        """
        Prepare a span for incremental export. This deduplicates the span name
        and returns the experiment_id and list of immutable Span objects to export.

        The returned list may contain more than one span if a retroactive rename
        of a previously-exported span is needed (the first span with a duplicate name).

        Args:
            otel_trace_id: The OpenTelemetry trace ID.
            span_id: The span ID of the span to export.

        Returns:
            A tuple of (experiment_id, spans_to_export). Returns (None, None) if
            the trace or span is not found.
        """
        with self._lock:
            mlflow_trace_id = self._otel_id_to_mlflow_trace_id.get(otel_trace_id)
            if mlflow_trace_id is None:
                return None, None
            trace = self._traces.get(mlflow_trace_id)
            if trace is None:
                return None, None

            span = trace.span_dict.get(span_id)
            if span is None:
                return None, None

            experiment_id = trace.info.experiment_id

            # Apply incremental dedup and collect spans to export
            retroactive_span_id = trace.deduplicate_span_name(span)

            spans_to_export = []
            # If a previously-exported span was retroactively renamed, re-export it
            if retroactive_span_id and retroactive_span_id in trace._exported_span_ids:
                retro_span = trace.span_dict.get(retroactive_span_id)
                if retro_span:
                    spans_to_export.append(retro_span.to_immutable_span())

            spans_to_export.append(span.to_immutable_span())
            trace._exported_span_ids.add(span_id)

            return experiment_id, spans_to_export

    def pop_trace(self, otel_trace_id: int) -> ManagerTrace | None:
        """
        Pop trace data for the given OpenTelemetry trace ID and
        return it as a ManagerTrace wrapper containing the trace and prompts.
        """
        with self._lock:
            mlflow_trace_id = self._otel_id_to_mlflow_trace_id.pop(otel_trace_id, None)
            internal_trace = self._traces.pop(mlflow_trace_id, None) if mlflow_trace_id else None
            if internal_trace is None:
                return None
            return ManagerTrace(
                trace=internal_trace.to_mlflow_trace(), prompts=internal_trace.prompts
            )

    def _check_timeout_update(self):
        """
        TTL/Timeout may be updated by users after initial cache creation. This method checks
        for the update and create a new cache instance with the updated timeout.
        """
        new_timeout = MLFLOW_TRACE_TIMEOUT_SECONDS.get()
        if new_timeout != getattr(self._traces, "timeout", None):
            if len(self._traces) > 0:
                _logger.warning(
                    f"The timeout of the trace buffer has been updated to {new_timeout} seconds. "
                    "This operation discards all in-progress traces at the moment. Please make "
                    "sure to update the timeout when there are no in-progress traces."
                )

            with self._lock:
                # We need to check here again in case this method runs in parallel
                if new_timeout != getattr(self._traces, "timeout", None):
                    self._traces = get_trace_cache_with_timeout()

    @classmethod
    def reset(cls):
        """Clear all the aggregated trace data. This should only be used for testing."""
        if cls._instance:
            with cls._instance._lock:
                cls._instance._traces.clear()
            cls._instance = None
