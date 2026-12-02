# CMPE 255 · Fall 2026 Data Preparation Assignment

Part 1 uses traditional data science and AutoViML to predict NYC Airbnb listing prices and forecast the next hour's mean active power for one household. Part 2 uses AI Data Science Team with local Ollama and `qwen3:4b` to explore the Airbnb dataset. The project owner confirmed that AI Data Science Team satisfies the course tool-selection requirement.

## Project structure

```text
README.md
.gitignore
Part1_Traditional_Data_Science/
    01_Tabular_Airbnb.ipynb
    02_TimeSeries_Electricity.ipynb
    README.md
    requirements.txt
    VIDEO_WALKTHROUGH_GUIDE.md
Part2_Agentic_EDA/
    .gitignore
    README.md
    requirements.txt
    run_preflight.py
    run_airbnb.py
    finalize_airbnb.py
    results/
        20261118T025712Z/
        20261118T030319Z/
```

## Run Stage 1

Download and extract `AB_NYC_2019.csv` from [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data). Upload the notebook to Google Colab, follow the install instructions in Section 1, and upload the CSV when prompted in Section 2. Local Jupyter is also supported. See the [Stage 1 README](Part1_Traditional_Data_Science/README.md) for the runtime and troubleshooting instructions.

## Run Stage 2

Download the [Kaggle electricity archive](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set), then extract `household_power_consumption.txt` beside the notebook or upload the TXT in Colab. The notebook covers raw minute readings, coverage-qualified hourly aggregation, daily load profiles and chronological forecast evaluation. See the [Part 1 README](Part1_Traditional_Data_Science/README.md#stage-2--household-electricity-forecasting) for the complete instructions and limitations.

Both notebooks use pandas, NumPy, Matplotlib, seaborn, SciPy, scikit-learn and AutoViML. The Part 1 README covers the Python 3.12 `.venv`, the **Python (CMPE 255)** Jupyter kernel and dependency troubleshooting. The [requirements file](Part1_Traditional_Data_Science/requirements.txt) records the shared environment.

## Saved Part 1 results

| Task | Best saved model | Holdout MAE | Holdout RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Airbnb nightly price | AutoViML boosted trees | $64.88 | $177.33 | 0.21 |
| Electricity next-hour forecast | AutoViML boosted trees | 0.34 kW | 0.49 kW | 0.53 |

Open the executed notebooks for the EDA, preprocessing, clustering, anomaly treatment, feature selection, and model comparisons. The electricity scores come from the chronological final test window. The successful AutoViML fits were verified locally on Windows with Python 3.12. Full hosted Colab execution remains unverified. [Airbnb notebook](Part1_Traditional_Data_Science/01_Tabular_Airbnb.ipynb) · [Electricity notebook](Part1_Traditional_Data_Science/02_TimeSeries_Electricity.ipynb)

## View or reproduce Part 2

The saved report covers 48,895 Airbnb listings and includes verified descriptive statistics, a price histogram, and median prices by room type. The first run supplied the EDA tool evidence. A chart-only retry supplied the generated code used for the two reviewed figures. Read the report directly or follow the Part 2 README for the Windows setup and offline verification command. The report can be read without starting Ollama. [Verified EDA report](Part2_Agentic_EDA/results/20261118T025712Z/airbnb/report.md) · [Part 2 setup and evidence](Part2_Agentic_EDA/README.md)

## Submission contents

Include the files in the project structure above, with notebook outputs and both saved Part 2 run directories intact. Obtain the two raw datasets from their linked sources. Keep the raw inputs, `.venv/`, AutoViML intermediates under `Part1_Traditional_Data_Science/price/`, local Ollama files, credentials, caches, and logs outside the submission.

## YouTube walkthroughs

### Part 1

- Stage 1 Airbnb video to be added after recording.
- Stage 2 electricity video to be added after recording.

See the [Part 1 walkthrough guide](Part1_Traditional_Data_Science/VIDEO_WALKTHROUGH_GUIDE.md).

### Part 2

Agentic EDA video link to be added after recording. [Part 2 recording plan](Part2_Agentic_EDA/README.md#video-walkthrough-plan)
