# ple-harness — `checkpoint-harness`

An agent harness for the Kaggle competition **Google — Agent Harness on
Physical-Engineering's Last Exam (PLE)**.

It is a custom tool-calling loop built on the competition's `taskbridge.py`.
Its one addition over the `minimal` sample is a **mandatory verification
round**: when the model first says it is done, the harness does not stop. It
sends a second prompt that makes the model list every deliverable the task asks
for, check each one in the container (exists, right format, answers the whole
task), fix gaps, and only then give the final summary that goes to the grader.

## Files

| File | What it is |
| --- | --- |
| `submission.yaml` | Entry name, `model_api`, install and serve commands, env |
| `serve.py` | The harness: the agent loop, tools, MCP servers, verification round |
| `taskbridge.py` | The competition's WebSocket serve-protocol library (copied from `google-research/ple`, Apache-2.0) |
| `requirements.txt` | `openai==3.26.1`, `websockets==15.0.1` |
| `tests/mock_roundtrip.py` | Offline end-to-end check: scripted model + mock evaluator over WebSocket |
| `LICENSE` | Apache-2.0 |

## How the loop works

1. Connects to every MCP server of the task and exposes its tools: directly
   when they are few (`≤ 64` tools and `≤ 60,000` chars of schema), otherwise
   as `mcp_list` + `mcp_call`.
2. Sends the system prompt, the task instruction, and the tools `bash`,
   `read_file`, `write_file` (plus the MCP tools).
3. Runs each tool call in the task container through `taskbridge`, clips long
   results, appends the minutes left to every tool result.
4. On a context-overflow 400 it shortens the oldest tool results and retries;
   on rate limits and 5xx it backs off (5, 15, 30, 60, 120 s).
5. When the model answers without a tool call, it starts a verification round
   (`VERIFY_ROUNDS`, default 1). The final summary is the reply after that.
6. `WRAP_UP_SEC` before the deadline (default 240 s) it asks for the summary
   with `tool_choice="none"` and returns whatever the model says.

## Settings (`env:` in `submission.yaml`)

| Variable | Default | Effect |
| --- | --- | --- |
| `VERIFY_ROUNDS` | `1` | Verification rounds after the model first says it is done |
| `WRAP_UP_SEC` | `240` | Seconds before the time limit when it asks for the summary |
| `REASONING_EFFORT` | `max` for Claude/GLM/GPT-6/DeepSeek, else `high` | Passed to the model |
| `MAX_OUTPUT_TOKENS` | `32000` | Lower it for a model with a small context window |

`model_api` is set to `google-cloud/claude-opus-5-5`; change it to any of the
sponsored `google-cloud/<id>` models.

## Run the offline check

```bash
pip install -r requirements.txt
python tests/mock_roundtrip.py
```

It starts a scripted OpenAI-compatible model and a mock evaluator that speaks
the serve protocol over a WebSocket, runs `serve.py` between them, and checks
that the tool calls, the usage frames, the verification round and the final
`done` message all arrive.

## Run on the real dev set (needs Docker, uv, a Hugging Face token and a model)

```bash
uv run python -m kit check ../ple-harness
uv run python eval/run.py ../ple-harness     # writes artifacts/
uv run python -m kit artifacts ../ple-harness
```
