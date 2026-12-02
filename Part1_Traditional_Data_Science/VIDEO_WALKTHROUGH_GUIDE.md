# Stage 1 video walkthrough guide

## Before recording

Start with the executed notebooks and saved figures in this repository. The successful AutoViML runs are documented from local Windows Jupyter. If the recording shows a live hosted Colab run, verify that environment before recording and use the setup sequence below.

For a live Colab demonstration, download and extract the Kaggle CSV. Open the notebook through **File → Upload notebook**. Use the Python 3.12 CPU environment and run the setup cell once, then restart the session. Run Section 2, select the extracted CSV, and run through the final results. In either recording format, confirm an AutoViML row appears before presenting its performance.

## Suggested presentation order

| Segment | What to show and explain |
| --- | --- |
| 1. Setup and goal | Show the Kaggle download, notebook upload, package setup, restart and CSV prompt. Run the loading cell. Define a listing, the nightly USD price target and the regression task. |
| 2. Raw inspection and EDA | Show `raw.info()`, missing percentages, price and minimum-night histograms and box plots. Compare borough and room-type counts and prices. Show the heatmap and geographic scatter, then describe an observed pattern from each. |
| 3. Quality and cleaning | Trace `invalid`, `usable_price` and the row-count report. Explain why a missing review rate can be filled with zero when the listing has zero reviews and why missing coordinates need a different strategy. Show the split here. |
| 4. Feature engineering and selection | Show `np.log1p`, `pd.cut`, the review month and the mutual-information ranking. Name included and excluded features from the run. Explain how the training-only imputer and encoder treat missing and unseen categories. |
| 5. Clustering | Show the scaled matrix, silhouette and inertia curves, PCA plot and median profile table. Explain how K-Means groups listings by distance and how PCA projects those assignments for display. Describe groups using their observed feature profiles. |
| 6. Anomalies | Show the IQR fences and Isolation Forest flags. Explain the difference between a domain-invalid value and a plausible rare listing. Show the 99th-percentile cap table and explain why valid high prices and holdout listings are retained. |
| 7. Baseline and AutoViML | Explain the training median and Ridge. Show the AutoViML call, its internal randomized search, the returned estimator and the target-free holdout inputs. Point out which prediction column feeds the comparison. |
| 8. Results and limits | Open the comparison, actual-versus-predicted and residual plots, and feature importance when available. Explain MAE in dollars, RMSE's sensitivity to large errors, and R² relative to a mean reference. Name the best model separately by each metric, using actual outputs. |

## Closing points

Show the Section 15 summary and describe what the data supports. Discuss the age of the snapshot, high-price tails, missing amenities and possible host overlap. Explain how a host-group split or newer time-based evaluation would test a different use case. If AutoViML failed, show the exact error and distinguish the manual reference scores from the pending AutoViML result.

# Stage 2 · Household electricity

## Setup and recording order

Show where to download and extract `household_power_consumption.txt`. For a live demonstration, open the Stage 2 notebook in local Jupyter with **Python (CMPE 255)** or follow the Colab setup before uploading the TXT. Show the chronological final test table from the executed notebook.

| Segment | What to show and explain |
| --- | --- |
| 1. Goal and source | Define mean active power in kW and the next-hour horizon. Show the semicolon delimiter, day-first timestamps, question marks or empty fields and the initial grid audit. |
| 2. Raw EDA | Compare the daily, weekly and monthly views. Show the distributions, hour-of-day and weekend profiles, rolling statistics, correlation heatmap and autocorrelation peaks. Use the saved observations to describe the patterns. |
| 3. Clock, missingness and aggregation | Show minute deduplication, `reindex` and `ffill(limit=5)`. Explain the 54 original minutes needed for an hourly power label and why sub-meter Wh totals require all 60 readings. |
| 4. Historical features and splits | Walk through `shift(lag - 1)` and `shift(-1)` for a 09:00 completed row and a 10:00 target. Explain trailing windows, known calendar features, mutual information and the chronological train, validation and final test dates. |
| 5. Clusters and anomalies | Show the complete daily profiles, silhouette scores and centers in kW. Contrast IQR hourly flags with daily Isolation Forest flags. Explain why the notebook keeps valid high demand events. |
| 6. Forecast models | Explain persistence and its missing-current-hour fallback, Ridge tuning on later validation hours, and the real AutoViML API call. Point out that AutoViML randomizes internally within training and receives no validation or test power labels. |
| 7. Evaluation | Show the same-timestamp test table, forecast trace, residuals and hourly errors. Explain MAE, RMSE and R² and state how much the best model improves on persistence using the actual run. |
| 8. Conclusions | Explain the single-household, historical period and coverage limitations. Describe why rolling one-hour forecasts and forecasts made a full day ahead use different information. Discuss whether the monthly error table suggests a pattern worth checking on later data. |
