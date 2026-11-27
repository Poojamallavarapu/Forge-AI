# ForgeAI Quality Report: `PartLookupAgent`

## 1. Executive Summary

- **Final Pass Rate:** 85.0% (17/20 cases)
- **Judge Self-Test:** PASS
- **Provider:** `ollama`
- **Agent Model:** `qwen2.5:7b` | **Judge Model:** `llama3.1:8b`
- **Total Tokens:** 59989 | **Total LLM Latency:** 4515.5s
- **Attached Tools:** calculator, csv_lookup
- **Eval Set Breakdown:** 20 total (answerable: 12, out_of_scope: 5, edge: 3)

## 2. Groundability Heatmap

| Topic | Status | Unsupported? | Score |
|---|---|---|---|
| part number | GREEN | False | 0.016 |
| unit price | GREEN | False | 0.016 |
| lead time | GREEN | False | 0.016 |
| stock levels | RED | True | 0.016 |
| total order cost | YELLOW | False | 0.033 |
| supplier delivery terms | GREEN | False | 0.033 |
| supplier return terms | RED | True | 0.031 |

## 3. Iteration Progression

_Single evaluation pass (0 critic iterations needed or executed)._

## 4. Judge Self-Test

- All 3 fake agents scored within expected bounds.

## 5. What Still Fails and Why

- **`ans_1`** (`unclassified`, verdict=fail): part_number: A-7832-BRG | description: Main Shaft Roller Bearing SKF-22220 | unit_price_usd: 450.00 | lead_time_days: 7 | supplier: Nordic Marine Spares | stock_qty: 14
- **`ans_2`** (`unclassified`, verdict=uncertain): Position-bias check disagreed across swapped chunk orders.
- **`ans_12`** (`unclassified`, verdict=uncertain): Position-bias check disagreed across swapped chunk orders.

## 6. Assumptions & Warnings

- Assumed: Is there a specific format or template for the output report that the assistant should follow? → No specific format is mentioned, but the report should include part numbers, unit prices, lead times, stock levels, total order costs, and relevant supplier terms.
- Assumed: Should the assistant handle multiple purchase requests simultaneously, or is each request processed individually? → Each request should be processed individually to ensure accuracy and avoid confusion.
- Assumed: Are there any specific suppliers that must be prioritized or avoided, and if so, which ones? → No specific suppliers are mentioned as being prioritized or avoided.
- Assumed: What is the expected response time for the assistant to provide information or process a request? → The expected response time is not specified, but it should be reasonable to meet the needs of the fleet purchasing team.
- Assumed: Are there any additional compliance or regulatory requirements that the assistant needs to adhere to when processing orders or interacting with suppliers? → No additional compliance or regulatory requirements are mentioned, but standard procurement practices and supplier agreements should be followed.
- Assumed: Is there a specific format or template for the output report that the assistant should follow? → No specific format is mentioned, but the report should include part numbers, unit prices, lead times, stock levels, total order costs, and relevant supplier terms.
- Assumed: Should the assistant handle multiple purchase requests simultaneously, or is each request processed individually? → Each request should be processed individually to ensure accuracy and avoid confusion.
- Assumed: Are there any specific suppliers that must be prioritized or avoided, and if so, which ones? → No specific suppliers are mentioned as being prioritized or avoided.
- Assumed: What is the expected response time for the assistant to provide information or process a request? → The expected response time is not specified, but it should be reasonable to meet the needs of the fleet purchasing team.
- Assumed: Are there any additional compliance or regulatory requirements that the assistant needs to adhere to when processing orders or interacting with suppliers? → No additional compliance or regulatory requirements are mentioned, but standard procurement practices and supplier agreements should be followed.
- ⚠ GROUNDABILITY GUARD: 'stock levels' is not supported by the documents and has been moved to must_refuse_topics. The agent will refuse questions about this topic.
- ⚠ GROUNDABILITY GUARD: 'supplier return terms' is not supported by the documents and has been moved to must_refuse_topics. The agent will refuse questions about this topic.
- Evalgen: only generated 5/6 valid out_of_scope cases.
- Evalgen: only generated 3/6 valid edge cases.
