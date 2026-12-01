"""Tests for the streamed function-call arguments side channel.

Covers the opt-in extension gate, item/index allocation and reuse by the
completed part path, and the "no double added" guard when the completed call
overtakes the side queue.
"""

from openai.types.realtime import (
    RealtimeConversationItemFunctionCall,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseOutputItemAddedEvent,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall

from speech_to_speech.api.openai_realtime.service import ResponseFunctionCallArgumentsProgressEvent
from speech_to_speech.api.openai_realtime.tool_call_stream import (
    FUNCTION_CALL_ARGUMENTS_PROGRESS_EXTENSION,
)
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantToolCallProgressEvent,
)
from speech_to_speech.pipeline.messages import AssistantToolCallPart

PROGRESS_TYPES = {"response.created", "response.output_item.added", "response.function_call_arguments.progress"}


def _enable_progress_extension(service, conn_id):
    session = service._state(conn_id).runtime_config.session
    session.extensions = [
        *list(getattr(session, "extensions", None) or []),
        FUNCTION_CALL_ARGUMENTS_PROGRESS_EXTENSION,
    ]


def _start_event(item_id="fc_1", call_id="call_1", name="show_document"):
    return AssistantToolCallProgressEvent(phase="start", item_id=item_id, call_id=call_id, name=name)


def _delta_event(delta, item_id="fc_1"):
    return AssistantToolCallProgressEvent(phase="delta", item_id=item_id, delta=delta)


def _completed_part(item_id="fc_1", call_id="call_1", name="show_document", arguments='{"title": "t"}'):
    tool = ResponseFunctionToolCall(
        type="function_call", call_id=call_id, name=name, arguments=arguments, id=item_id, status="completed"
    )
    return AssistantOutputEvent(parts=[AssistantToolCallPart(tool=tool)], output_sequence=0)


def test_extension_disabled_streams_nothing(service, conn_id):
    events = service.dispatch_pipeline_event(conn_id, _start_event())
    assert events == []
    events = service.dispatch_pipeline_event(conn_id, _delta_event('{"ti'))
    assert events == []
    # The standard path still delivers the complete call.
    events = service.dispatch_pipeline_event(conn_id, _completed_part())
    types = [getattr(e, "type", None) for e in events]
    assert "response.output_item.added" in types
    assert "response.function_call_arguments.done" in types
    assert "response.function_call_arguments.progress" not in types


def test_stream_opens_item_then_appends_deltas(service, conn_id):
    _enable_progress_extension(service, conn_id)

    started = service.dispatch_pipeline_event(conn_id, _start_event())
    types = [getattr(e, "type", None) for e in started]
    assert types == ["response.created", "response.output_item.added"]
    added = started[1]
    assert isinstance(added.item, RealtimeConversationItemFunctionCall)
    assert added.item.id == "fc_1" and added.item.call_id == "call_1" and added.item.name == "show_document"
    assert added.item.arguments == "" and added.item.status == "in_progress"

    streamed = service.dispatch_pipeline_event(conn_id, _delta_event('{"title": '))
    assert len(streamed) == 1
    progress = streamed[0]
    assert isinstance(progress, ResponseFunctionCallArgumentsProgressEvent)
    assert progress.type == "response.function_call_arguments.progress"
    assert progress.item_id == "fc_1" and progress.call_id == "call_1" and progress.name == "show_document"
    assert progress.delta == '{"title": ' and progress.output_index == added.output_index

    streamed = service.dispatch_pipeline_event(conn_id, _delta_event('"t"}'))
    assert streamed[0].delta == '"t"}' and streamed[0].output_index == added.output_index


def test_completed_part_reuses_streamed_item(service, conn_id):
    _enable_progress_extension(service, conn_id)
    service.dispatch_pipeline_event(conn_id, _start_event())
    service.dispatch_pipeline_event(conn_id, _delta_event('{"title": "t"}'))

    events = service.dispatch_pipeline_event(conn_id, _completed_part())
    added = [e for e in events if getattr(e, "type", None) == "response.output_item.added"]
    assert added == []  # no second added: the streamed one stands
    done_args = [e for e in events if isinstance(e, ResponseFunctionCallArgumentsDoneEvent)]
    assert len(done_args) == 1
    assert done_args[0].item_id == "fc_1" and done_args[0].arguments == '{"title": "t"}'
    state = service._state(conn_id)
    assert 0 in state.pending_function_calls  # completed call replaces the in-progress one
    assert state.function_call_stream == {}  # stream entry consumed, not leaked


def test_completed_part_reuses_item_when_provider_renames_id(service, conn_id):
    _enable_progress_extension(service, conn_id)
    service.dispatch_pipeline_event(conn_id, _start_event(item_id="fc_open"))
    service.dispatch_pipeline_event(conn_id, _delta_event('{"title": "t"}', item_id="fc_open"))

    # Strata-style providers may close the call under a different item id;
    # call_id stays stable and must be the fallback join key.
    events = service.dispatch_pipeline_event(conn_id, _completed_part(item_id="fc_renamed"))
    added = [e for e in events if getattr(e, "type", None) == "response.output_item.added"]
    assert added == []  # no second added despite the renamed id
    done_args = [e for e in events if isinstance(e, ResponseFunctionCallArgumentsDoneEvent)]
    assert len(done_args) == 1
    assert done_args[0].item_id == "fc_open" and done_args[0].arguments == '{"title": "t"}'
    state = service._state(conn_id)
    assert state.function_call_stream == {}


def test_completed_call_first_suppresses_late_start(service, conn_id):
    _enable_progress_extension(service, conn_id)
    events = service.dispatch_pipeline_event(conn_id, _completed_part())
    assert any(isinstance(e, ResponseOutputItemAddedEvent) for e in events)
    late = service.dispatch_pipeline_event(conn_id, _start_event())
    assert late == []  # never open the same item twice
    late_delta = service.dispatch_pipeline_event(conn_id, _delta_event("x"))
    assert late_delta == []


def test_progress_lost_midstream_is_ignored_until_done(service, conn_id):
    _enable_progress_extension(service, conn_id)
    service.dispatch_pipeline_event(conn_id, _start_event())
    state = service._state(conn_id)
    state.function_call_stream.clear()  # simulate the completed part having consumed it
    assert service.dispatch_pipeline_event(conn_id, _delta_event("x")) == []


def test_incomplete_open_call_closes_at_response_done(service, conn_id):

    _enable_progress_extension(service, conn_id)
    service.dispatch_pipeline_event(conn_id, _start_event())
    state = service._state(conn_id)
    # The response ends without the completed part (cancelled generation): the
    # opened item must not keep a dangling index and the stream map must clear.
    service.response._end_response(conn_id, "cancelled")
    assert state.function_call_stream == {}
    assert service._state(conn_id).next_output_index == 0
