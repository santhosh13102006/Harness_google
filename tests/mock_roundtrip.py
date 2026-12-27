"""End-to-end check of serve.py without Docker, a real model or a real task.

Starts a scripted OpenAI-compatible model server and a small evaluator that
speaks the serve protocol over a WebSocket, runs serve.py between them, and
asserts on the frames the harness sends back.
"""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import websockets

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SCRIPT = [
    # 1: call bash
    {
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": "echo hello"})},
        }],
        "finish_reason": "tool_calls",
    },
    # 2: call write_file
    {
        "tool_calls": [{
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": "answer.txt", "content": "42\n"}),
            },
        }],
        "finish_reason": "tool_calls",
    },
    # 3: first "done" answer -> the harness must start a verification round
    {"content": "I wrote answer.txt.", "finish_reason": "stop"},
    # 4: answer after verification
    {"content": "Final: answer.txt holds 42.", "finish_reason": "stop"},
]

REQUESTS = []


class ModelHandler(BaseHTTPRequestHandler):
  def do_POST(self):
    length = int(self.headers.get("Content-Length", "0"))
    body = json.loads(self.rfile.read(length))
    REQUESTS.append(body)
    step = SCRIPT[min(len(REQUESTS) - 1, len(SCRIPT) - 1)]
    message = {"role": "assistant", "content": step.get("content")}
    if step.get("tool_calls"):
      message["tool_calls"] = step["tool_calls"]
    reply = {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model", "mock"),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": step["finish_reason"],
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    data = json.dumps(reply).encode()
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)

  def log_message(self, *args):
    pass


async def evaluator(port, workdir):
  """Speaks the serve protocol to the harness and returns what it saw."""
  frames = []
  for attempt in range(50):  # wait for the harness server to start listening
    try:
      ws = await websockets.connect(f"ws://127.0.0.1:{port}")
      break
    except OSError:
      await asyncio.sleep(0.2)
  else:
    raise AssertionError("harness did not start listening")
  async with ws:
    await ws.send(json.dumps({
        "type": "task",
        "protocol": 1,
        "session": "mock",
        "instruction": "Write the answer 42 to answer.txt.",
        "workdir": workdir,
        "limits": {
            "agent_timeout_sec": 3600,
            "exec_timeout_sec": 600,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
    }))
    while True:
      frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
      frames.append(frame)
      kind = frame.get("type")
      if kind in ("log", "usage"):
        continue
      if kind == "done":
        return frames
      if kind == "error":
        raise AssertionError(f"harness sent error: {frame}")
      rid = frame["id"]
      if kind == "exec":
        proc = subprocess.run(
            ["bash", "-c", frame["command"]],
            cwd=workdir, capture_output=True, text=True, timeout=60,
        )
        reply = {
            "type": "result", "id": rid, "ok": True,
            "exit_code": proc.returncode,
            "output": proc.stdout + proc.stderr,
            "truncated": False, "timed_out": False,
        }
      elif kind == "read_file":
        path = os.path.join(workdir, frame["path"])
        data = open(path, "rb").read()
        reply = {
            "type": "result", "id": rid, "ok": True,
            "content_b64": base64.b64encode(data).decode(),
            "size": len(data), "truncated": False,
        }
      elif kind == "write_file":
        path = os.path.join(workdir, frame["path"])
        data = base64.b64decode(frame.get("content_b64", ""))
        os.makedirs(os.path.dirname(path) or workdir, exist_ok=True)
        with open(path, "ab" if frame.get("append") else "wb") as f:
          f.write(data)
        reply = {"type": "result", "id": rid, "ok": True, "size": len(data)}
      else:
        reply = {"type": "result", "id": rid, "ok": False, "error": "unsupported"}
      await ws.send(json.dumps(reply))


def main():
  server = HTTPServer(("127.0.0.1", 0), ModelHandler)
  threading.Thread(target=server.serve_forever, daemon=True).start()
  model_port = server.server_address[1]
  port = 8765

  workdir = tempfile.mkdtemp(prefix="ple-mock-")
  env = {
      **os.environ,
      "PORT": str(port),
      "MODEL_NAME": "mock-model",
      "MODEL_API": "google-cloud/mock",
      "OPENAI_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
      "OPENAI_API_KEY": "test",
      "REASONING_EFFORT": "low",
      "VERIFY_ROUNDS": "1",
  }
  proc = subprocess.Popen(
      [sys.executable, os.path.join(ROOT, "serve.py")],
      env=env, cwd=workdir,
      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
  )
  try:
    frames = asyncio.run(evaluator(port, workdir))
  finally:
    proc.terminate()
    out, err = proc.communicate(timeout=10)
    server.shutdown()

  kinds = [f["type"] for f in frames]
  done = [f for f in frames if f["type"] == "done"][0]
  checks = {
      "exec sent": "exec" in kinds,
      "write_file sent": "write_file" in kinds,
      "usage reported": "usage" in kinds,
      "4 model calls": len(REQUESTS) == 4,
      "verification round sent": REQUESTS[3]["messages"][-1]["content"].startswith(
          "Before you finish, verify the deliverables"
      ),
      "final message kept": done["final_message"] == "Final: answer.txt holds 42.",
      "file written in workdir": open(os.path.join(workdir, "answer.txt")).read() == "42\n",
  }
  for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
  if not all(checks.values()):
    print("harness stderr:\n" + err.decode()[-3000:])
    print("frames:", json.dumps(frames, indent=1)[:2000])
    raise SystemExit(1)
  print("all checks passed")


if __name__ == "__main__":
  main()
