"""Generate Airbnb analysis and chart source with the official local agents."""

import argparse
import ast
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from ai_data_science_team.agents import DataVisualizationAgent, data_visualization_agent
from ai_data_science_team.ds_agents import EDAToolsAgent
import pandas as pd

from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = "../Part1_Traditional_Data_Science/AB_NYC_2019.csv"


def serial(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return repr(value)


class Trace(BaseCallbackHandler):
    def __init__(self):
        self.events = []

    def on_llm_end(self, response, **kwargs):
        self.events.append({"llm_end": [[serial(item.message) for item in row
                                         if hasattr(item, "message")]
                                        for row in response.generations]})

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.events.append({"tool_start": (serialized or {}).get("name"), "input": input_str})

    def on_tool_end(self, output, **kwargs):
        self.events.append({"tool_end": serial(output)})


GENERATED_TOKENS = 4096
TIMEOUT = 180


def checked_model(record, context, temperature=0):
    url = os.environ["CMPE255_MODEL_BASE_URL"]
    model_id = os.environ["CMPE255_MODEL_ID"]
    if url != "http://127.0.0.1:11435" or model_id != "qwen3:4b":
        raise ValueError("Use the approved Part 2 loopback service and existing model")
    requests = record["requests"] = []

    def capture(request):
        if str(request.url) != url + "/api/chat":
            raise ValueError("Unexpected request destination")
        body = json.loads(request.content)
        timeout = dict(request.extensions.get("timeout", {}))
        options = body.get("options") or {}
        evidence = {
            "model": body.get("model"), "think": body.get("think"),
            "options": options, "timeout_seconds": timeout,
            "roles": [message.get("role") for message in body.get("messages", [])],
            "no_think_present": any("/no_think" in str(message.get("content", ""))
                                    for message in body.get("messages", [])),
            "tools": [tool.get("function", {}).get("name") for tool in body.get("tools", [])],
        }
        requests.append(evidence)
        assert evidence["model"] == model_id and evidence["no_think_present"]
        assert options.get("num_predict") == GENERATED_TOKENS
        assert options.get("num_ctx") == context and timeout.get("read") == TIMEOUT

    return ChatOllama(
        model=model_id, base_url=url, reasoning=True, temperature=temperature, seed=42,
        num_ctx=context, num_predict=GENERATED_TOKENS, keep_alive="5m",
        client_kwargs={"timeout": TIMEOUT, "trust_env": False, "event_hooks": {"request": [capture]}},
    )


def load_dataset(relative_path):
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError("Supply a dataset path relative to the Part 2 directory")
    frame = pd.read_csv(ROOT / path)
    required = {"price", "room_type", "neighbourhood_group", "minimum_nights", "id"}
    if not required <= set(frame.columns):
        raise ValueError("The CSV is missing expected Airbnb columns")
    return frame


def run_eda(record, frame, prompt, expected_tool):
    trace = Trace()
    model = checked_model(record, 8192)
    agent = EDAToolsAgent(model=model, invoke_react_agent_kwargs={"recursion_limit": 8})
    try:
        agent.invoke_agent(data_raw=frame, user_instructions=prompt,
                           config={"callbacks": [trace], "recursion_limit": 10})
        record["tool_calls"] = agent.get_tool_calls()
        record["artifacts"] = agent.get_artifacts()
        record["answer"] = agent.get_ai_message()
        assert expected_tool in record["tool_calls"], f"No {expected_tool} tool call"
        assert any(event.get("tool_start") == expected_tool for event in trace.events)
        assert any("tool_end" in event for event in trace.events), "No tool completion"
    finally:
        record["trace"] = trace.events


def run_chart(record, frame, prompt, temperature=0):
    trace = Trace()
    record["prompt"] = prompt
    model = checked_model(record, 8192, temperature=temperature)
    agent = DataVisualizationAgent(model=model, n_samples=0, bypass_recommended_steps=True,
                                   bypass_explain_code=True)

    class PendingReview(Exception):
        pass

    def capture_only(*args, **kwargs):
        record["source"] = kwargs["code_snippet"] if "code_snippet" in kwargs else args[0]
        raise PendingReview("Generated code captured for review")

    try:
        with patch.object(data_visualization_agent, "run_code_sandboxed_subprocess", capture_only):
            agent.invoke_agent(data_raw=frame, user_instructions=prompt, max_retries=0,
                               config={"callbacks": [trace], "recursion_limit": 12})
    except PendingReview:
        record["status"] = "pending_review"
    finally:
        record["trace"] = trace.events
    assert record.get("source"), "No chart code captured"


def main(out, relative_path, charts_only=False):
    out = Path(out)
    frame = load_dataset(relative_path)
    with (ROOT / relative_path).open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    if os.environ.get("CMPE255_CONTEXT") != "8192":
        raise ValueError("The Airbnb run requires the accepted 8192-token context")
    results = {
        "dataset": relative_path,
        "dataset_sha256": fingerprint,
        "shape": list(frame.shape),
        "packages": {name: version(name) for name in
                     ["ai-data-science-team", "langchain-ollama", "langgraph", "pandas", "plotly"]},
        "settings": {"model": "qwen3:4b", "num_ctx": 8192, "num_predict": 4096,
                     "read_timeout_s": 180, "eda_temperature": 0, "chart_temperature": 0.2, "seed": 42},
    }

    def run(name, invoke, *args):
        record = results[name] = {}
        started = time.monotonic()
        print(f"Airbnb agent task: {name}", flush=True)
        try:
            invoke(record, *args)
            if record.get("source"):
                (out / f"{name}.py.txt").write_text(record["source"], encoding="utf-8")
                if not any(isinstance(node, ast.FunctionDef) for node in ast.parse(record["source"]).body):
                    raise ValueError("The framework extracted no Python function")
            else:
                record["status"] = "tool_completed"
        except Exception as error:
            record["status"] = "failed"
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            record["seconds"] = round(time.monotonic() - started, 2)
            normalized = json.loads(json.dumps(results, default=serial), parse_constant=lambda _: None)
            (out / "evidence.json").write_text(
                json.dumps(normalized, indent=2, allow_nan=False), encoding="utf-8")

    if not charts_only:
        run("structure", run_eda, frame,
            "Call explain_data with n_sample=0 and skip_stats=false. Then summarize shape, "
            "missing fields, categorical cardinalities, and possible data-quality concerns. /no_think",
            "explain_data")
        run("distributions", run_eda, frame.drop(columns=["name", "host_name"], errors="ignore"),
            "Use describe_dataset. Summarize price quartiles and range, minimum_nights extremes, "
            "and the most frequent room_type and neighbourhood_group. /no_think",
            "describe_dataset")
    run("price_distribution", run_chart, frame[["price"]],
        "Plotly histogram of price using all rows. Axis titles Price (USD) and Listings. "
        "Use go.Histogram. Return the Plotly figure dictionary. /no_think", 0.2)
    run("room_price", run_chart, frame[["room_type", "price"]],
        "Plotly bar chart of median price by room_type. Axis titles Room type and Median price (USD). "
        "Return the Plotly figure dictionary. /no_think", 0.2)
    return not any(isinstance(value, dict) and value.get("status") == "failed"
                   for value in results.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--charts-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if main(args.output, args.dataset, args.charts_only) else 1)
