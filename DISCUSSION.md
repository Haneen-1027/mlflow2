# MlflowV3SpanExporter: Design Analysis

## How are spans currently exported by the exporter?

The `MlflowV3SpanExporter` (defined in `mlflow/tracing/export/mlflow_v3.py`) implements the OpenTelemetry `SpanExporter` interface, but it does **not** export individual spans. Instead, it exports entire traces as a single unit when the root span finishes.

The `export()` method (line 41) receives a sequence of `ReadableSpan` objects from the span processor. It immediately filters out any non-root spans (line 50: `if span._parent is not None` — skip). For each root span, it calls `InMemoryTraceManager.get_instance().pop_trace(span.context.trace_id)` (line 54) to retrieve the complete, assembled trace — including all child spans that were accumulated in memory.

The retrieved `ManagerTrace` contains an immutable `Trace` object (with `TraceInfo` metadata and `TraceData` holding all spans) plus any associated `PromptVersion` objects. The exporter then either queues this trace for asynchronous export or exports it synchronously via `_log_trace()` (lines 70-79).

The `_log_trace()` method (line 81) performs two backend calls:
1. `self._client.start_trace(trace.info)` — creates the trace record in the MLflow tracking server.
2. `self._client._upload_trace_data(returned_trace_info, trace.data)` — uploads the full span data to blob/artifact storage.

Prompt linking is done asynchronously in a separate thread regardless of the sync/async export mode (lines 98-110).

## Why does the current implementation mainly export traces when the root span finishes?

The design is rooted in how the `BaseMlflowSpanProcessor` (in `mlflow/tracing/processor/base_mlflow.py`) handles span lifecycle events:

1. **`on_start()`** (line 52): When the root span starts, it calls `_start_trace()` which creates a `TraceInfo` with `state=TraceState.IN_PROGRESS`, resolves the experiment ID, and registers the trace in the `InMemoryTraceManager`. For non-root spans, it simply associates them with the existing trace via the `REQUEST_ID` attribute.

2. **`on_end()`** (line 81): This method **returns immediately** for any non-root span (`if span._parent is not None: return` at line 89). Only when the root span ends does it proceed to finalize the trace — updating timing, duration, state, token usage aggregation, and span name deduplication (lines 92-99). It then calls `super().on_end(span)`, which triggers `SimpleSpanProcessor.on_end()`, which calls `self.span_exporter.export([span])`.

This design choice exists because the root span, by definition in OpenTelemetry's tree-structured tracing model, is the last span to finish. Since child spans must complete before their parent, and the root span is the top-level parent, its completion signals that all spans in the trace are done. This allows the exporter to:

- Collect the complete trace in a single export operation rather than making incremental API calls.
- Compute final trace-level metadata (total duration, aggregated token usage, request/response previews) that depend on all spans being finished.
- Send the trace as one atomic unit, avoiding partial trace states on the server.

## How does the exporter track spans internally and associate them with traces and experiments?

The `InMemoryTraceManager` singleton (`mlflow/tracing/trace_manager.py`) is the central data structure:

**Data structures:**
- `_traces: dict[str, _Trace]` (line 68) — A TTL-backed cache mapping MLflow trace IDs to `_Trace` objects. Each `_Trace` contains:
  - `info: TraceInfo` — metadata including trace ID, `TraceLocation` (which holds the experiment ID), state, tags, and timing.
  - `span_dict: dict[str, LiveSpan]` — a dictionary mapping span IDs to mutable `LiveSpan` objects.
  - `prompts: list[PromptVersion]` — prompts to link to the trace.
- `_otel_id_to_mlflow_trace_id: dict[int, str]` (line 71) — Maps OpenTelemetry's integer trace IDs to MLflow's string trace IDs.

**Lifecycle:**
1. **Trace registration** (`register_trace`, line 74): When a root span starts, the processor creates a `TraceInfo` (with experiment association resolved via `_get_experiment_id_for_trace`) and registers it. The experiment ID is determined by precedence: explicit span attribute > `set_destination()` > active MLflow run > default experiment.

2. **Span registration** (`register_span`, line 88): Each span (root and child) is added to the parent trace's `span_dict` keyed by span ID. The span's `request_id` attribute links it to the correct trace.

3. **Trace retrieval** (`pop_trace`, line 161): When the root span ends, `pop_trace()` atomically removes the trace from both `_traces` and `_otel_id_to_mlflow_trace_id`, converts all mutable `LiveSpan` objects to immutable `Span` objects via `_Trace.to_mlflow_trace()`, and returns the result as a `ManagerTrace`.

All access is serialized through a `threading.Lock` (line 72).

## What limitations does this design create?

### 1. All-or-nothing export tied to root span completion

The entire trace is buffered in memory and exported only when the root span finishes. For **long-running traces** (e.g., an agent loop running for minutes or hours), no data reaches the server until the very end. If the process crashes or is killed before the root span completes, the entire trace — including all finished child spans — is lost. The TTL cache (`MLFLOW_TRACE_BUFFER_TTL_SECONDS` / `MLFLOW_TRACE_TIMEOUT_SECONDS`) provides a safety net by expiring stale traces, but expired traces are force-ended with an error status (`timeout.py`, line 218: `root_span.end()`), not incrementally persisted.

### 2. Memory pressure from in-memory buffering

All spans for all in-progress traces are held in memory in the `InMemoryTraceManager`. For traces with many spans or traces with large input/output attributes, this can consume significant memory. The cache has a `maxsize` (`MLFLOW_TRACE_BUFFER_MAX_SIZE`), but this limits the number of concurrent traces, not the total memory used. A single trace with thousands of spans would still be held entirely in memory.

### 3. No incremental visibility

Users and monitoring systems cannot observe a trace's progress while it is in flight. The trace only appears in the MLflow UI after the root span ends and the full export completes. For debugging long-running operations or observing live system behavior, this means there is no partial trace visibility.

### 4. Distributed system assumptions

The design assumes that all spans for a trace arrive in the same process. In a distributed system where spans are generated across multiple services:

- Each service would have its own `InMemoryTraceManager` instance. There is no mechanism to merge spans from different processes into a single trace before export.
- The root span must finish in the same process where it started, since `pop_trace()` must find the trace in the local `_traces` dict.
- If child spans finish in a different process than the root span, they would never be registered in the root span's `InMemoryTraceManager` and would be silently dropped.

The `on_start()` handler in `BaseMlflowSpanProcessor` (line 65) explicitly handles the case where a non-root span arrives but no trace ID is found — it logs a debug message and returns without doing anything, effectively dropping the span.

### 5. Rigid root-span-as-signal assumption

The design assumes all child spans complete before the root span, which is the standard OpenTelemetry model. However, this breaks in scenarios with:

- **Fire-and-forget child spans**: Background tasks spawned by the root operation that may outlive it.
- **Asynchronous fan-out**: Parallel operations where the root span may close before all children complete (e.g., if using a "best effort" pattern).
- **Streaming responses**: Where the root span might be ended early while downstream processing spans continue.

In these cases, the `span_dict` at the time of root span completion may be missing spans that haven't finished yet, resulting in an incomplete trace being exported.

### 6. Single-shot export with no retry for span data

The `_log_trace` method makes two sequential calls — `start_trace` and `_upload_trace_data`. If the first succeeds but the second fails, the trace metadata exists on the server but the span data is missing, resulting in a trace record with no content. The error is logged as a warning (line 96) but there is no retry mechanism or compensation logic.
