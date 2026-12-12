"""为模型组装当前轮和最近可见对话，完整消息历史仍由 checkpointer 保存。"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

_DIALOGUE_TEXT_LIMIT = 600


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def recent_dialogue(messages: list[BaseMessage], *, limit: int = 3) -> list[BaseMessage]:
    """取当前轮之前的对话，每轮只保留面向用户的最终回复。"""
    current_user_seen = False
    dialogue: list[BaseMessage] = []
    reply: AIMessage | None = None
    turns = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            if not current_user_seen:
                current_user_seen = True
                continue
            if reply is not None:
                dialogue.append(reply)
            dialogue.append(HumanMessage(content=message.text[:_DIALOGUE_TEXT_LIMIT]))
            reply = None
            turns += 1
            if turns == limit:
                break
        elif (
            current_user_seen and reply is None and isinstance(message, AIMessage)
            and not message.tool_calls and message.name != "planner" and message.text
        ):
            reply = AIMessage(content=message.text[:_DIALOGUE_TEXT_LIMIT])
    return list(reversed(dialogue))


def latest_tool_batch(turn: list[BaseMessage]) -> list[BaseMessage]:
    """返回本轮最后一批完整的调用和结果，保留 provider 所需的消息配对。"""
    for index in range(len(turn) - 1, -1, -1):
        message = turn[index]
        if isinstance(message, AIMessage) and message.tool_calls:
            results: list[BaseMessage] = []
            for result in turn[index + 1:]:
                if not isinstance(result, ToolMessage):
                    break
                results.append(result)
            ids = [result.tool_call_id for result in results]
            calls = [call.get("id") for call in message.tool_calls]
            return [message, *results] if ids == calls else []
    return []
