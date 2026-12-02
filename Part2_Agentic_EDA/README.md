# CMPE 255 ? Part 2 Agentic EDA

The official AI Data Science Team agents analyzed all 48,895 NYC Airbnb listings. Start with the [verified report](results/20261118T025712Z/airbnb/report.md) for findings, charts, and evidence. The saved report and evidence work without Ollama. The HTML charts require access to the Plotly.js CDN. Open the saved Plotly JSON with Plotly for offline viewing.

## Local setup

Use Windows and Python 3.12. Create an environment in this folder after downloading it.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

A live rerun requires the separate, existing Coworkers Ollama executable and model store with qwen3:4b. Supply their locations at launch. The runner starts its own loopback process on port 11435 with a temporary profile and cloud use disabled. It uses an 8,192-token context, 4,096 maximum generated tokens, a 180-second HTTP read timeout, and /no_think prompts. The CSV, executable, weights, and virtual environment are local prerequisites.

## Run the official agents

The Part 2 runner uses the existing Part 1 CSV as read-only input. From this folder, run:

```powershell
$runtime = Resolve-Path ../../personal-ai-coworkers/.runtime/ollama_local
.\.venv\Scripts\python.exe run_preflight.py --ollama "$runtime/bin/ollama.exe" --models "$runtime/models" --port 11435 --context 8192 --dataset ../Part1_Traditional_Data_Science/AB_NYC_2019.csv
```

The dataset argument is relative to this folder. If starting from a fresh checkout, extract AB_NYC_2019.csv from the [Kaggle NYC Airbnb dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) and provide its relative path. The local model files are a prerequisite supplied outside this repository. The runner launches the independent Ollama process and stores only Airbnb analysis metadata and artifacts in `results/`. Keep tool review and hash approval in the workflow.

The official EDA agent receives the full dataset for schema and missingness, with zero sample rows requested. The numeric and categorical summary omits listing and host names. The visualization agent receives only the columns needed for each chart. It uses every listing. Generation captures the exact code before execution and stops there.

Open both generated `*.py.txt` files and verify that they only transform the supplied DataFrame and construct Plotly figures. Compute each approved source hash from its exact UTF-8 text in the evidence JSON. Pass those hashes to the offline verifier:

```powershell
.\.venv\Scripts\python.exe finalize_airbnb.py results/<run-id>/airbnb/evidence.json --approve price_distribution=<reviewed-sha256> --approve room_price=<reviewed-sha256>
```

The verifier uses the framework's subprocess executor, checks trace categories, axes and values against the input, and writes the Markdown report, Plotly JSON and interactive HTML. The HTML figures use the Plotly.js CDN. The JSON figures can be viewed with the installed Plotly package. No model calls are made during verification.

### Verified run

The first run executed both EDA tools. Its original chart prompts reached the output cap. A chart-only retry used shorter prompts at temperature 0.2 and supplied the source for both reviewed figures. Those shorter prompts are now the default. The saved run summaries also list transient logs and generated source files from the live runs. The preserved evidence JSON contains the chart source, and the final report links the reviewed copies. To reproduce the offline verification from the saved evidence, use:

```powershell
.\.venv\Scripts\python.exe finalize_airbnb.py results/20261118T025712Z/airbnb/evidence.json --chart-evidence results/20261118T030319Z/airbnb/evidence.json --approve price_distribution=0ed62e1a3d2891ed1c6f7b6c6bc55dac2a99a7f2cfa7d32fbba4eda5696e839d --approve room_price=d979d1de91d0f221222a01fc04d964e00940fe6d08b26fa3f4a896ad36079615
```

- [Final EDA report](results/20261118T025712Z/airbnb/report.md)
- [Price histogram](results/20261118T025712Z/airbnb/price_distribution.html) and [room-type medians](results/20261118T025712Z/airbnb/room_price.html)
- [EDA tool evidence](results/20261118T025712Z/airbnb/evidence.json) and [chart-generation evidence](results/20261118T030319Z/airbnb/evidence.json)

## Video walkthrough plan

Use the saved run for the demonstration. Open the verified report, both evidence files, and the reviewed charts before recording. Use the saved Plotly JSON if the chart CDN is unavailable.

| Segment | What to show and explain |
| --- | --- |
| Dataset and setup | Open the Part 2 folder, show where the Part 1 CSV belongs, and explain the Python 3.12 environment and local Ollama model prerequisite. |
| Launch and prompts | Show the README command and the package, model, and loopback checks in `run_preflight.py`. In `run_airbnb.py`, point to the natural-language instructions passed to the EDA and visualization agents. |
| Tool execution | Open the first run's evidence for `explain_data` and `describe_dataset`. Show a recorded tool call and its output. Explain how the report uses the verified tool statistics when the narrative omits numbers. |
| Chart generation and review | Open the chart-only retry evidence and the two reviewed sources. Trace how the runner captures generated code and how `finalize_airbnb.py` checks the approved source hash, runs the chart function, and validates its axes and values. |
| Results and limitations | Open the report, histogram, and room-type median chart. Explain the $106 overall median, the $160, $70, and $45 room-type medians, and the distinction between raw advertised prices and model-ready data. Close by showing where the reader can find the evidence and verification files. |
