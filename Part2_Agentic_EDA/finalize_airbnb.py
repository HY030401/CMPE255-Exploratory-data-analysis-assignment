"""Verify official-agent evidence and execute only explicitly approved chart code."""

import argparse
import base64
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from ai_data_science_team.utils.sandbox import run_code_sandboxed_subprocess
import numpy as np
import pandas as pd
from plotly.graph_objects import Figure

ROOT = Path(__file__).resolve().parent
BINS = [0, 50, 100, 150, 200, 300, 500, 1000, float("inf")]
BIN_LABELS = ["0–49", "50–99", "100–149", "150–199", "200–299", "300–499", "500–999", "1000+"]
ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room"]


def verify_structure(record, frame):
    tool = next(event["tool_end"] for event in record["trace"]
                if isinstance(event.get("tool_end"), dict)
                and event["tool_end"].get("name") == "explain_data"
                and event["tool_end"].get("status") == "success")
    content = tool["content"]
    body = content if isinstance(content, str) else "\n".join(
        part if isinstance(part, str) else part.get("text", "") for part in content
    )
    assert f"Shape: {len(frame)} rows x {len(frame.columns)} columns" in body
    missing = body.split("Missing Value Percentage:", 1)[1].split("Unique Value Counts:", 1)[0]
    unique = body.split("Unique Value Counts:", 1)[1].split("Data (first", 1)[0]
    result = {"missing_pct": {}, "unique": {}}
    for field in frame:
        pct = float(re.search(rf"(?m)^\s*{re.escape(field)}: ([\d.]+)%", missing)[1])
        cardinality = int(re.search(rf"(?m)^\s*{re.escape(field)}: (\d+)", unique)[1])
        assert abs(pct - frame[field].isna().mean() * 100) <= 0.00501
        assert cardinality == frame[field].nunique()
        result["missing_pct"][field] = pct
        result["unique"][field] = cardinality
    return result


def verify_distributions(record, frame, out):
    artifact = record["artifacts"]
    artifact = artifact.get("describe_dataset", artifact)
    result = pd.DataFrame(artifact["describe_df"]).set_index("stat")
    for field in ["price", "minimum_nights"]:
        expected = frame[field].describe()
        np.testing.assert_allclose(result.loc[expected.index, field].astype(float), expected)
    categories = ["room_type", "neighbourhood_group"]
    for field in categories:
        counts = frame[field].value_counts()
        assert result.loc["top", field] == counts.index[0]
        assert int(result.loc["freq", field]) == int(counts.iloc[0])
        assert int(result.loc["unique", field]) == len(counts)
    result[["price", "minimum_nights", *categories]].to_csv(out / "verified_descriptive_statistics.csv")
    return {
        "price": {key: float(result.loc[key, "price"]) for key in ("min", "25%", "50%", "75%", "mean", "max")},
        "maximum_minimum_nights": int(result.loc["max", "minimum_nights"]),
        **{key: {"top": result.loc["top", key], "freq": int(result.loc["freq", key])}
           for key in categories},
    }


def execute_chart(name, record, frame, approval, out):
    source = record["source"]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest != approval:
        raise ValueError("Generated code does not match the manually approved SHA-256")
    if name == "price_distribution":
        data = frame[["price"]]
        expected_x = BIN_LABELS
        bins = pd.cut(frame["price"], BINS, labels=BIN_LABELS, right=False)
        expected_y = bins.value_counts().reindex(BIN_LABELS).tolist()
        x_title, y_title = "Price (USD)", "Listings"
    else:
        data = frame[["room_type", "price"]]
        expected_x = ROOM_TYPES
        expected_y = frame.groupby("room_type")["price"].median().reindex(ROOM_TYPES).tolist()
        x_title, y_title = "Room type", "Median price (USD)"
    with TemporaryDirectory(prefix="cmpe255-airbnb-chart-") as temp, chdir(temp):
        obj, error = run_code_sandboxed_subprocess(
            code_snippet=source, function_name="data_visualization", data=data.to_dict(),
            timeout=15, memory_limit_mb=512, data_format="dataframe",
        )
    if error:
        raise RuntimeError(error)
    figure = Figure(obj)
    assert len(figure.data) == 1
    trace = figure.data[0]

    def trace_values(values):
        if isinstance(values, dict) and "bdata" in values:
            return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).tolist()
        return list(values)

    observed_x = trace_values(trace.x)
    if trace.type == "histogram" and name == "price_distribution":
        assert trace.histfunc in (None, "count") and trace.histnorm in (None, "")
        assert trace.y is None, "Expected an unweighted price histogram"
        np.testing.assert_array_equal(np.sort(observed_x), np.sort(frame["price"].dropna()))
    else:
        assert trace.type == "bar"
        assert len(observed_x) == len(set(observed_x)) == len(expected_x)
        assert set(observed_x) == set(expected_x)
        observed_y = dict(zip(observed_x, trace_values(trace.y), strict=True))
        np.testing.assert_allclose([observed_y[x] for x in expected_x], expected_y, rtol=0, atol=0)
    actual_x_title = figure.layout.xaxis.title.text
    actual_y_title = figure.layout.yaxis.title.text
    assert actual_x_title and x_title.casefold() == actual_x_title.strip().casefold()
    assert actual_y_title and y_title.casefold() == actual_y_title.strip().casefold()
    figure.write_json(out / f"{name}.json")
    figure.write_html(out / f"{name}.html", include_plotlyjs="cdn")
    (out / f"{name}.reviewed.py.txt").write_text(source, encoding="utf-8")
    return {"sha256": digest, "type": trace.type, "x": expected_x, "y": expected_y,
            "x_title": actual_x_title, "y_title": actual_y_title,
            "input_price_count": len(observed_x) if trace.type == "histogram" else None}


def make_report(evidence, checks, frame, fingerprint, chart_link=None):
    lines = [
        "# NYC Airbnb Agentic EDA", "",
        f"The input contains **{len(frame):,} listings and {len(frame.columns)} columns**. "
        "The official AI Data Science Team agents used local qwen3:4b through ChatOllama. "
        "Requests used an 8,192-token context, a 4,096-token generation limit, a 180-second read timeout, "
        "and /no_think.", "", f"Source CSV SHA-256: {fingerprint}.", "", "## Verified findings", "",
    ]
    structure = checks["structure"].get("verified")
    if structure:
        lines += ["The explain_data tool reported these missing rates. Values were checked against the CSV.", "",
                  "| Field | Missing |", "| --- | ---: |"]
        lines.extend(f"| {field} | {pct:.2f}% |" for field, pct in
                     sorted(structure["missing_pct"].items(), key=lambda item: -item[1]) if pct > 0)
        lines += ["", f"The source has {structure['unique']['neighbourhood_group']} borough groups, "
                   f"{structure['unique']['neighbourhood']} neighborhoods and "
                   f"{structure['unique']['room_type']} room types.", ""]
    distribution = checks["distributions"].get("verified")
    if distribution:
        p = distribution["price"]
        lines += [
            f"The describe_dataset artifact gives price quartiles of **${p['25%']:,.0f}, "
            f"${p['50%']:,.0f} and ${p['75%']:,.0f}**, a mean of **${p['mean']:,.2f}**, "
            f"and a range of **${p['min']:,.0f}–${p['max']:,.0f}**. The maximum minimum-stay "
            f"entry was **{distribution['maximum_minimum_nights']:,} nights**. The mean, median "
            "and extremes point to a right tail and values worth reviewing before modeling.", "",
            f"The most frequent room type was **{distribution['room_type']['top']}** "
            f"({distribution['room_type']['freq']:,} listings). The most frequent borough group was "
            f"**{distribution['neighbourhood_group']['top']}** "
            f"({distribution['neighbourhood_group']['freq']:,} listings).", "",
            "The agent's narrative response left placeholders for several numbers. This report uses "
            "the executed tool's verified artifact for those values.", "",
        ]
    lines += [f"Independent quality checks found **{int(frame['price'].eq(0).sum()):,} zero-price records** "
              f"and **{int(frame['id'].duplicated().sum()):,} duplicate listing IDs**. "
              "These validation checks supplement the agent artifacts. All source rows were retained.", "",
              "## Reviewed charts", ""]
    for name, title in [("price_distribution", "Listing counts by raw nightly-price bin"),
                        ("room_price", "Median raw nightly price by room type")]:
        chart = checks[name].get("verified")
        if chart:
            lines += [f"### {title}", "",
                      f"[Interactive chart]({name}.html) · [Plotly JSON]({name}.json) · [Reviewed source]({name}.reviewed.py.txt)",
                      ""]
            if chart["type"] == "histogram":
                lines += [f"The histogram trace contains all {chart['input_price_count']:,} raw prices. "
                           "Plotly chooses display bins. The fixed-bin counts below are independent "
                           "reference totals for interpreting the raw distribution.", ""]
            lines += ["| Category | Verified value |", "| --- | ---: |"]
            lines.extend(f"| {x} | {y:,.0f} |" for x, y in zip(chart["x"], chart["y"]))
            lines.append("")
    lines += ["## Execution and limitations", "", "| Task | Agent time | Verification |",
              "| --- | ---: | --- |"]
    for name, check in checks.items():
        verdict = "Passed" if "verified" in check else check["error"].replace("|", "/")
        lines.append(f"| {name} | {evidence[name]['seconds']:.2f} s | {verdict} |")
    lines += ["", "The chart source was reviewed and hash-approved before running in the official "
              "subprocess executor. Chart values were checked independently. The HTML files load "
              "Plotly.js from its CDN. The JSON figures can be opened locally. These prices are "
              "advertised rates in a historical snapshot, and the room-type comparison is descriptive.", "",
              "[Agent calls and artifacts](evidence.json) · [Independent verification](verification.json) · "
              "[Runtime and resource metadata](../results.json)", ""]
    if chart_link:
        lines += ["The initial chart prompts reached the generation cap. A separate chart-only run used "
                  "shorter prompts and temperature 0.2. The EDA tool calls were reused from the first run.", "",
                  f"[Chart-only agent evidence]({chart_link})", ""]
    return "\n".join(lines)


def main(path, approvals, chart_path=None):
    path = path.resolve(strict=True)
    out = path.parent
    evidence = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    relative = Path(evidence["dataset"])
    if relative.is_absolute():
        raise ValueError("Dataset path must be relative to Part 2")
    source = ROOT / relative
    with source.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    assert evidence.get("dataset_sha256", fingerprint) == fingerprint, "CSV changed since agent run"
    frame = pd.read_csv(source)
    assert list(frame.shape) == evidence["shape"]
    if chart_path:
        charts = json.loads(chart_path.read_text(encoding="utf-8"))
        assert charts["dataset_sha256"] == fingerprint and charts["shape"] == evidence["shape"]
        for name in ("price_distribution", "room_price"):
            evidence[name] = charts[name]
    checks = {}
    for name in ("structure", "distributions", "price_distribution", "room_price"):
        check = checks[name] = {}
        start = time.monotonic()
        try:
            record = evidence[name]
            assert record["status"] != "failed", record.get("error", "Agent failed")
            if name == "structure":
                check["verified"] = verify_structure(record, frame)
            elif name == "distributions":
                check["verified"] = verify_distributions(record, frame, out)
            else:
                check["verified"] = execute_chart(name, record, frame, approvals.get(name), out)
        except Exception as error:
            check["error"] = f"{type(error).__name__}: {error}"
        finally:
            check["verification_seconds"] = round(time.monotonic() - start, 2)
    (out / "verification.json").write_text(json.dumps(
        {"dataset_sha256": fingerprint, "checks": checks}, ensure_ascii=False, indent=2, allow_nan=False
    ), encoding="utf-8")
    chart_link = Path(os.path.relpath(chart_path.resolve(), out)).as_posix() if chart_path else None
    (out / "report.md").write_text(make_report(evidence, checks, frame, fingerprint, chart_link), encoding="utf-8")
    for name, check in checks.items():
        print(name, "verified" if "verified" in check else check["error"])
    return all("verified" in check for check in checks.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--chart-evidence", type=Path)
    parser.add_argument("--approve", action="append", default=[], metavar="CHART=SHA256")
    args = parser.parse_args()
    raise SystemExit(0 if main(args.evidence, dict(item.split("=", 1) for item in args.approve),
                               args.chart_evidence) else 1)
