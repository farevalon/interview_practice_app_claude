"""LangChain backend (Settings -> LLM backend): the same chat requests as llm_api.llm_chat(), built as LCEL chains.

llm_api.llm_chat() prepares everything that both backends share (messages with the defensive rules and data tags,
model parameters, cost guard) and records the usage afterwards; only the request itself differs:

    free text:  ChatPromptTemplate(system + MessagesPlaceholder) | ChatOpenAI
    JSON:       ChatPromptTemplate(system + MessagesPlaceholder) | ChatOpenAI.with_structured_output(Schema, strict)

The documents and answers are passed as template *variables* (never as template text), so curly braces in user text
are not parsed as placeholders. ChatOpenAI uses the official openai client underneath, so its errors are the same
openai exceptions that llm_api.send() retries and translates.
"""
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

PROMPT = ChatPromptTemplate.from_messages([("system", "{system}"), MessagesPlaceholder("history")])


def chat_model(model: str, api_key: str, base_url: str, max_tokens: int, temperature: float | None,
               extra_body: dict, timeout: int = 120) -> ChatOpenAI:
    """ChatOpenAI pointed at OpenRouter. Retries are done by llm_api.send(), and the Chat Completions API is forced
    (OpenRouter's OpenAI-compatible endpoint), because ChatOpenAI may otherwise switch to the Responses API."""
    return ChatOpenAI(model=model, api_key=api_key, base_url=base_url, max_tokens=max_tokens,
                      temperature=temperature, extra_body=extra_body, max_retries=0, timeout=timeout,
                      use_responses_api=False,
                      default_headers={"HTTP-Referer": "http://localhost:8501", "X-Title": "Interview Practice App"})


def _inputs(messages: list[dict]) -> dict:
    """OpenAI-style message dicts -> template variables (all system messages joined, then the conversation)."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    history = [AIMessage(m["content"]) if m["role"] == "assistant" else HumanMessage(m["content"])
               for m in messages if m["role"] != "system"]
    return {"system": system, "history": history}


def run(llm: ChatOpenAI, messages: list[dict], schema: type[BaseModel] | None = None) -> tuple[str, dict | None, Any]:
    """Invoke the chain. Returns (text, usage dict incl. OpenRouter's cost, finish_reason).
    With a schema, text is the raw JSON of the answer; llm_api.ask_json() validates it like on the SDK backend."""
    if schema is None:
        message = (PROMPT | llm).invoke(_inputs(messages))
    else:
        structured = llm.with_structured_output(schema, method="json_schema", strict=True, include_raw=True)
        message = (PROMPT | structured).invoke(_inputs(messages))["raw"]
    meta = message.response_metadata or {}
    return message.text.strip(), meta.get("token_usage"), meta.get("finish_reason")
