# NYC Airbnb Agentic EDA

The input contains **48,895 listings and 16 columns**. The official AI Data Science Team agents used local qwen3:4b through ChatOllama. Requests used an 8,192-token context, a 4,096-token generation limit, a 180-second read timeout, and /no_think.

Source CSV SHA-256: e420db40ff10fcb40efc1b5b1648ee0b18a48f4e4537155cecc59fe95d18783a.

## Verified findings

The explain_data tool reported these missing rates. Values were checked against the CSV.

| Field | Missing |
| --- | ---: |
| last_review | 20.56% |
| reviews_per_month | 20.56% |
| host_name | 0.04% |
| name | 0.03% |

The source has 5 borough groups, 221 neighborhoods and 3 room types.

The describe_dataset artifact gives price quartiles of **$69, $106 and $175**, a mean of **$152.72**, and a range of **$0–$10,000**. The maximum minimum-stay entry was **1,250 nights**. The mean, median and extremes point to a right tail and values worth reviewing before modeling.

The most frequent room type was **Entire home/apt** (25,409 listings). The most frequent borough group was **Manhattan** (21,661 listings).

The agent's narrative response left placeholders for several numbers. This report uses the executed tool's verified artifact for those values.

Independent quality checks found **11 zero-price records** and **0 duplicate listing IDs**. These validation checks supplement the agent artifacts. All source rows were retained.

## Reviewed charts

### Listing counts by raw nightly-price bin

[Interactive chart](price_distribution.html) · [Plotly JSON](price_distribution.json) · [Reviewed source](price_distribution.reviewed.py.txt)

The histogram trace contains all 48,895 raw prices. Plotly chooses display bins. The fixed-bin counts below are independent reference totals for interpreting the raw distribution.

| Category | Verified value |
| --- | ---: |
| 0–49 | 5,027 |
| 50–99 | 16,850 |
| 100–149 | 10,033 |
| 150–199 | 7,200 |
| 200–299 | 5,867 |
| 300–499 | 2,683 |
| 500–999 | 937 |
| 1000+ | 298 |

### Median raw nightly price by room type

[Interactive chart](room_price.html) · [Plotly JSON](room_price.json) · [Reviewed source](room_price.reviewed.py.txt)

| Category | Verified value |
| --- | ---: |
| Entire home/apt | 160 |
| Private room | 70 |
| Shared room | 45 |

## Execution and limitations

| Task | Agent time | Verification |
| --- | ---: | --- |
| structure | 124.09 s | Passed |
| distributions | 58.84 s | Passed |
| price_distribution | 93.38 s | Passed |
| room_price | 30.56 s | Passed |

The chart source was reviewed and hash-approved before running in the official subprocess executor. Chart values were checked independently. The HTML files load Plotly.js from its CDN. The JSON figures can be opened locally. These prices are advertised rates in a historical snapshot, and the room-type comparison is descriptive.

[Agent calls and artifacts](evidence.json) · [Independent verification](verification.json) · [Runtime and resource metadata](../results.json)

The initial chart prompts reached the generation cap. A separate chart-only run used shorter prompts and temperature 0.2. The EDA tool calls were reused from the first run.

[Chart-only agent evidence](../../20261118T030319Z/airbnb/evidence.json)
