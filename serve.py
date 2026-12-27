# Copyright 2026 Balaji
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""checkpoint-harness: a tool-calling loop with a mandatory verification round.

The model works the task in the task container with bash, read_file and
write_file, plus every tool of the task's MCP servers. When it first says it is
done, the harness does not stop: it sends a verification round that makes the
model list the deliverables the task asks for, check each one in the container,
fix gaps, and only then give the final summary.
"""

import asyncio
import json
import os
import re

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = int(os.environ.get("WRAP_UP_SEC", "240"))
# Verification rounds after the model first says it is done.
VERIFY_ROUNDS = int(os.environ.get("VERIFY_ROUNDS", "1"))
RESULT_CHARS = 20_000  # a longer tool result loses its middle
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
MAX_NUDGES = 3  # empty or cut-off replies that get a "continue" before we stop
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control.
CACHE_MARK = "claude" in MODEL.lower()
# MCP tools are exposed one by one up to these limits; past them the model
# gets mcp_list and mcp_call instead.
DIRECT_MCP_CHARS = 60_000
MAX_DIRECT_MCP = 64

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. Read the task and the files it points to before you start. Compute with \
code, not by hand. Write each deliverable exactly where and in the format the task asks, then open it again to check \
it. When you are done, reply without calling a tool: a short summary of each deliverable, where it is, and the key \
results."""

WRAP_UP = {
    "role": "user",
    "content": "Time is almost up. Stop and reply with your summary.",
}

VERIFY = (
    "Before you finish, verify the deliverables. List every file the task asks"
    " for and what it must contain. Check each one in the container: it exists,"
    " it is in the format asked for, and it answers every part of the task"
    " (re-open the file or run a check). Fix any gap you find. Then reply"
    " without calling a tool: the final summary with each deliverable, its"
    " path, and the key numbers."
)


def tool(tool_name, description, **params):
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": tool_name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS`."""
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends, with Claude cache markers."""
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def unique_name(name, taken):
  """Returns `name`, or `name_2`, `name_3` ... when it is already taken."""
  if name not in taken:
    return name
  n = 2
  while f"{name}_{n}" in taken:
    n += 1
  return f"{name}_{n}"


def format_mcp_result(result):
  """Turns an MCP `tools/call` result into text for the model."""
  parts = []
  content = result.get("content") if isinstance(result.get("content"), list) else []
  for item in content:
    if not isinstance(item, dict):
      continue
    kind = item.get("type")
    if kind == "text":
      parts.append(str(item.get("text", "")))
    elif kind == "resource":
      parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
    elif kind == "resource_link":
      parts.append(str(item.get("uri", "")))
    else:
      parts.append(json.dumps(item)[:2000])
  text = "\n".join(p for p in parts if p) or json.dumps(result)[:RESULT_CHARS]
  if result.get("isError"):
    text = "error: " + text
  return clip(text)


class MCPHub:
  """The task's MCP servers and the tools they offer the model."""

  def __init__(self, session):
    self.session = session
    self.calls = {}  # function name -> (MCPClient, tool name)
    self.catalog = {}  # function name -> (server, description)
    self.schemas = {}  # function name -> the tool's inputSchema
    self.tools = []

  @classmethod
  async def load(cls, session):
    """Connects to every MCP server of the task and builds its tool list."""
    hub = cls(session)
    for spec in session.mcp_servers:
      server = spec.get("name") or "mcp"
      mcp = taskbridge.MCPClient(
          session, spec["url"], client="checkpoint-harness"
      )
      try:
        await mcp.initialize()
        found = await mcp.list_tools()
      except (
          taskbridge.TaskError,
          taskbridge.MCPError,
          RuntimeError,
          ValueError,
      ) as exc:
        await session.log(f"MCP server {server} unavailable: {exc}")
        continue
      for t in found:
        name = unique_name(
            re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}__{t['name']}"),
            hub.calls,
        )
        hub.calls[name] = (mcp, t["name"])
        hub.catalog[name] = (server, (t.get("description") or t["name"])[:1024])
        hub.schemas[name] = t.get("inputSchema") or {}
      await session.log(f"MCP server {server}: {len(found)} tools")
    if hub.calls:
      hub._expose()
    return hub

  def _expose(self):
    """Exposes MCP tools directly, or as mcp_list and mcp_call when too many."""
    direct = []
    for name in self.calls:
      schema = self.schemas.get(name) or {}
      parameters = {
          k: v for k, v in schema.items() if k != "$schema"
      } or {"type": "object", "properties": {}}
      direct.append({
          "type": "function",
          "function": {
              "name": name,
              "description": self.catalog[name][1],
              "parameters": parameters,
          },
      })
    if (
        len(json.dumps(direct)) <= DIRECT_MCP_CHARS
        and len(direct) <= MAX_DIRECT_MCP
    ):
      self.tools = direct
    else:
      self.tools = [
          tool(
              "mcp_list",
              "List the task's MCP tools: name and what each does.",
              query="string",
          ),
          tool(
              "mcp_call",
              "Call one of the task's MCP tools. Use a name from mcp_list.",
              name="string",
              arguments="string",
          ),
      ]

  async def call(self, name, arguments):
    """Calls MCP tool `name` with `arguments` and returns text for the model."""
    mcp, tool_name = self.calls[name]
    try:
      result = await mcp.call_tool(tool_name, arguments)
    except (taskbridge.TaskError, taskbridge.MCPError, ValueError) as exc:
      return f"error: {type(exc).__name__}: {exc}"
    return format_mcp_result(result)


async def run_tool(session, fn, hub):
  """Executes one tool call in the task container and returns its output."""
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "mcp_list":
      query = str(args.get("query", "")).lower()
      lines = [
          f"{n} ({s}): {d}"
          for n, (s, d) in hub.catalog.items()
          if not query or query in n.lower() or query in d.lower()
      ]
      return clip("\n".join(lines) or "no matching MCP tools")
    if name == "mcp_call":
      target = args["name"]
      if target not in hub.calls:
        return f"error: there is no MCP tool named {target}"
      inner = args.get("arguments") or "{}"
      if isinstance(inner, str):
        inner = json.loads(inner)
      if not isinstance(inner, dict):
        return "error: arguments must be a JSON object"
      return await hub.call(target, inner)
    if name in hub.calls:
      return await hub.call(name, args)
    return f"error: there is no tool named {name}"
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters."""
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry it."""
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def solve(session):
  """Runs the loop on `session` and returns the final summary message."""
  hub = await MCPHub.load(session)
  tools = TOOLS + hub.tools
  messages = [
      {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
      {"role": "user", "content": session.instruction},
  ]
  verifies, nudges, head = 0, 0, ""
  waits = iter(RETRY_WAITS)
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < WRAP_UP_SEC
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    try:  # a call still running when the wrap-up starts is stopped
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          None if left is None or wrap_up else left - WRAP_UP_SEC,
      )
    except asyncio.TimeoutError:
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, WRAP_UP_SEC):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if text:
      session.final_message = text  # what taskbridge sends if time runs out
    # Send the message back as the endpoint returned it: Gemini refuses a tool
    # call that comes back without its thought signature.
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      if wrap_up:
        return session.final_message
      if cut or not message.content:  # cut off at the output limit, or empty
        if nudges == MAX_NUDGES:
          return session.final_message
        nudges, head = nudges + 1, text
        if message.content:
          messages.append(turn)
        messages.append({
            "role": "user",
            "content": (
                "Your reply was cut off; continue where it stopped."
                if cut
                else "Continue the task, and finish with your summary."
            ),
        })
        continue
      if verifies < VERIFY_ROUNDS:  # the model said done: make it check
        verifies, nudges, head = verifies + 1, 0, ""
        messages.append(turn)
        messages.append({"role": "user", "content": VERIFY})
        await session.log("verification round")
        continue
      return session.final_message
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"], hub)
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1][
          "content"
      ] += f"\n[{int(session.time_left() // 60)} minutes left]"


if __name__ == "__main__":
  taskbridge.run(solve)
