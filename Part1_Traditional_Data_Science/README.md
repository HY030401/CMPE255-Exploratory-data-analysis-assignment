# Stage 1 · NYC Airbnb price regression

The [notebook](01_Tabular_Airbnb.ipynb) explores the 2019 listing snapshot, audits and cleans it, builds pricing predictors, profiles clusters and investigates anomalies. It evaluates a median regressor, Ridge and genuine AutoViML on the same held-out listings.

## Google Colab

1. Download [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) and extract `AB_NYC_2019.csv`. The notebook needs only the CSV.
2. In Colab, choose **File → Upload notebook** and select `01_Tabular_Airbnb.ipynb`. In **Runtime → Change runtime type**, use a CPU runtime with Python 3.12. Select **2026.07** under **Runtime Version** if the default uses Python 3.13 and that version is available. The loading cell prints the Python version after the CSV loads. [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)
3. Uncomment the `%pip install` line in Section 1, run it once, then restart the session. Comment that line again to skip repeated installs.
4. Run Section 2 and select the extracted CSV in the upload dialog. Once the load succeeds, run the remaining cells in order.
5. Confirm Section 13 prints the AutoViML version, signature, fitted estimator and selected inputs. In Section 14, check that the comparison includes an AutoViML row. Use Sections 14 and 15 and the [walkthrough guide](VIDEO_WALKTHROUGH_GUIDE.md) to explain the actual results.

Colab session resets may clear uploaded files and installed packages. Always read the installation output before restarting. The pins reflect AutoViML 0.2.2's dependency ranges, including NumPy below 2, SciPy 1.11.4 and scikit-learn up to 1.5.2. Setuptools supplies the legacy `distutils` module on Python 3.12. Section 13 supplies legacy IPython and SciPy aliases if they are missing and uses in-process search workers so they can see those aliases. The notebook uses scikit-learn's one-hot encoder. AutoViML 0.2.2's package metadata does not require `category_encoders`. If hosted Colab cannot resolve the pins, use a Python 3.12 local kernel. [AutoViML package](https://pypi.org/project/autoviml/) · [Upstream dependency declarations](https://github.com/AutoViML/Auto_ViML/blob/master/setup.py)

## Local Jupyter on Windows

From the project root, open PowerShell. Create the environment if it does not already exist, then activate it and install the requirements:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Part1_Traditional_Data_Science/requirements.txt
python -m pip check
python -m ipykernel install --sys-prefix --name cmpe255 --display-name "Python (CMPE 255)"
python -m jupyter notebook
```

If `py` is unavailable, use the full path to your Python 3.12 executable for the creation command. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the remaining commands. The kernel registration uses the active environment's own Jupyter directory.

If a restricted terminal prevents Jupyter from writing to your user profile, run these commands from the project root in that terminal before registering the kernel or launching Jupyter.

```powershell
$env:IPYTHONDIR = "$PWD\.venv\ipython"
$env:JUPYTER_CONFIG_DIR = "$PWD\.venv\jupyter-config"
$env:JUPYTER_DATA_DIR = "$PWD\.venv\jupyter-data"
$env:JUPYTER_RUNTIME_DIR = "$PWD\.venv\jupyter-runtime"
```

Open the notebook and select **Python (CMPE 255)** in the kernel picker. Place the CSV alongside the notebook or edit `CSV_PATH` in Section 2, then run Sections 2–15. Colab also supports connecting to a compatible [local runtime](https://research.google.com/colaboratory/local-runtimes.html).

## What to check

The included notebook outputs show a verified Windows run with Python 3.12.14 and AutoViML 0.2.2. AutoViML trained on 39,107 listings and was evaluated on 9,777 held-out listings. Hosted Colab execution uses the same core package pins and still needs to be run in Colab.

- Sections 3–6 show the raw EDA, data quality findings and row accounting. Positive prices stay eligible, including extremes.
- Sections 7–11 fit statistical preprocessing, feature selection and anomaly thresholds on training data. A fixed 99th-percentile cap is applied to two predictors using training quantiles. The holdout price and row membership are preserved after splitting.
- Sections 12–15 produce predictions, scores and charts. AutoViML runs a boosted-tree search by default. Set `RUN_BAGGED_VARIANT = True` to add a longer, optional bagged-tree experiment.
- Verify installation with `python -m pip show autoviml` and `python -m pip check`. Section 13 tests the actual import, fit and prediction path.
- Keep the XGBoost 1.6.2 pin for AutoViML's boosted-tree workflow. With 1.7.6 the Windows run failed during cross-validation with a `QuantileDMatrix` error. On Windows, pip's check may flag the 1.6.2 wheel because its internal wheel metadata lists a CPython 3.9 tag. The published wheel filename is tagged for Python 3 on Windows AMD64, and the installed library imported and trained in the Python 3.12 synthetic check. [Official XGBoost 1.6.2 release](https://pypi.org/project/xgboost/1.6.2/)
- If pip reports “No matching distribution found,” read the preceding lines or retry with `python -m pip -v install -r Part1_Traditional_Data_Science/requirements.txt`. On this Windows machine, `WinError 10013` indicated the pip process could not connect to official PyPI. PyPI publishes the 0.2.2 wheel. Run pip from a terminal with HTTPS access to PyPI and keep TLS verification enabled. [AutoViML on PyPI](https://pypi.org/project/autoviml/)
- If Section 13 fails, keep the exact traceback and check Python and package versions. Sections 14 and 15 can report the manual references independently. The coursework's AutoViML requirement needs a successful AutoViML result.
- AutoViML writes its intermediate and prediction CSVs under `price/` in the notebook's working directory. The generated regression CSVs, local dataset and `.venv` are ignored by Git.

# Stage 2 · Household electricity forecasting

The [Stage 2 notebook](02_TimeSeries_Electricity.ipynb) forecasts mean active power for the upcoming hour from data available at the forecast issue time. At each hour boundary it uses the completed hour, earlier readings and the upcoming hour's calendar. The evaluation advances one hour at a time and assumes actual readings become available for later forecasts.

The saved outputs come from a complete Windows run of the 2,075,259-row Kaggle file using the existing Python 3.12 environment. AutoViML imported, fitted an XGBoost regressor and predicted both chronological holdout windows. The notebook casts the training target to float64 because AutoViML 0.2.2 interprets the float32 target as classification.

## Run the electricity notebook

1. Download and extract **household_power_consumption.txt** from the [Kaggle electricity dataset](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). Its source is the [UCI Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
2. For local Jupyter, place the TXT beside the notebook or in the project root. Reuse the Python 3.12 `.venv` and select **Python (CMPE 255)** using the local instructions above. Leave the Colab install line commented out and run Sections 2–16.
3. For Colab, upload the notebook and select a Python 3.12 CPU runtime under **Runtime → Change runtime type**. The **2026.07** runtime is one option if available. Uncomment and run the Section 1 install line once, then restart the session. Run Section 2 and upload the extracted TXT. Continue through Section 16. Hosted Colab has not been tested. [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)

## Notebook map and limitations

| Sections | What to check |
| --- | --- |
| 1–5 | Study design, semicolon-delimited input, raw EDA, calendar patterns, autocorrelation and the measurement audit |
| 6–8 | Regular minute grid, bounded past-only fill, observed coverage for hourly targets, lag and rolling alignment |
| 9–11 | Training-only mutual information, daily K-Means, hourly IQR and daily Isolation Forest |
| 12–16 | Chronological periods, persistence and Ridge, AutoViML and same-timestamp validation and test comparisons |

The 54-of-60 rule excludes under-covered target hours from scoring. Valid spikes remain in the series. The notebook leaves wall-clock timestamps timezone-naive. Results describe one household and assume rolling access to newly completed hours. AutoViML 0.2.2 randomizes its internal training folds. Its reported forecast scores come from the external chronological windows, whose targets are kept outside the library.

The raw TXT is ignored by Git. The [walkthrough guide](VIDEO_WALKTHROUGH_GUIDE.md#stage-2--household-electricity) covers the recording sequence. Video to be added after recording.

## Dataset attribution

- Dgomonov's *New York City Airbnb Open Data* Kaggle data card lists the dataset under CC0. [Kaggle data card](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- Georges Hebrail and Alice Berard, *Individual Household Electric Power Consumption*, UCI Machine Learning Repository, CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C58K54)
