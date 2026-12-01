"""Opt-in streaming of function-call arguments as the model writes them.

The standard OpenAI Realtime protocol only publishes a function call once its
arguments are complete (``response.output_item.added`` with the item, then
``response.function_call_arguments.done`` with the full payload). Clients that
render a tool-call payload for the user (e.g. a growing document panel) want
the payload while the model is still writing it.

This module declares the progressive server event. It is only sent when the
client opts in through ``session.extensions`` with
``speech_to_speech.function_call_arguments.progress``. Every ``item_id`` /
``output_index`` matches the one used by the standard ``added`` / ``done``
events, so a client can simply append deltas between those two.
"""

from typing import Literal

from pydantic import BaseModel, Field

FUNCTION_CALL_ARGUMENTS_PROGRESS_EXTENSION = "speech_to_speech.function_call_arguments.progress"


class ResponseFunctionCallArgumentsProgressEvent(BaseModel):
    """One raw chunk of a function call's arguments, streamed while open.

    The accumulated deltas are advisory; the standard
    ``response.function_call_arguments.done`` event remains the authoritative
    full payload and may supersede (or fill gaps left by dropped) deltas.
    """

    type: Literal["response.function_call_arguments.progress"] = "response.function_call_arguments.progress"
    event_id: str
    item_id: str
    call_id: str = ""
    name: str = ""
    delta: str = Field(default="")
    output_index: int
    response_id: str
