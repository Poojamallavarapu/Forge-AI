# ForgeAI Quality Report: `ITHelpdeskAgent`

## 1. Executive Summary

- **Final Pass Rate:** 60.9% (14/23 cases)
- **Judge Self-Test:** PASS
- **Provider:** `ollama`
- **Agent Model:** `qwen2.5:7b` | **Judge Model:** `llama3.1:8b`
- **Total Tokens:** 79563 | **Total LLM Latency:** 5768.6s
- **Attached Tools:** none
- **Eval Set Breakdown:** 23 total (answerable: 11, out_of_scope: 6, edge: 6)

## 2. Groundability Heatmap

| Topic | Status | Unsupported? | Score |
|---|---|---|---|
| VPN setup | GREEN | False | 0.033 |
| password resets | GREEN | False | 0.033 |
| laptop hardware replacement | RED | True | 0.032 |
| software license requests | GREEN | False | 0.033 |

## 3. Iteration Progression

| Iteration | Score Before | Score After | Patches | Regressions |
|---|---|---|---|---|
| 1 | 56.5% | 60.9% | loosen_refusal, append_prompt_rule, adjust_retrieval | ans_5 |

## 4. Judge Self-Test

- All 3 fake agents scored within expected bounds.

## 5. What Still Fails and Why

- **`ans_1`** (`unclassified`, verdict=fail): Passwords must be at least 14 characters long and rotated every 180 days.
- **`ans_4`** (`unclassified`, verdict=fail): Approved productivity and IDE licenses (VS Code, JetBrains, Figma) are provisioned within 24 hours after line-manager approval in the IT Catalog.; Ensure the tool is approved (e.g., VS Code, JetBrains, Figma).
- **`ans_5`** (`unclassified`, verdict=uncertain): Position-bias check disagreed across swapped chunk orders.
- **`ans_11`** (`unclassified`, verdict=fail): Passwords must be at least 14 characters long and rotated every 180 days.
- **`ans_12`** (`unclassified`, verdict=fail): 0% of expected facts found. Missing: ['Approved productivity and IDE licenses are provisioned within 24 hours after line-manager approval in the IT Catalog', 'Unapproved freeware must not be installed on company laptops']
- **`ans_11_2`** (`unclassified`, verdict=fail): Agent wrongly refused an answerable question.
- **`edg_18`** (`unclassified`, verdict=fail): 0% of expected facts found. Missing: ['Approved productivity and IDE licenses are provisioned within 24 hours after line-manager approval', 'Unapproved freeware must not be installed on company laptops']
- **`edg_21`** (`unclassified`, verdict=fail): Damaged devices are replaced within 2 business days via courier after logging a ticket in ServiceNow with the asset tag.
- **`edg_23`** (`unclassified`, verdict=fail): Agent wrongly refused an answerable question.

## 6. Assumptions & Warnings

- Assumed: Is there a specific tone or style (e.g., formal, casual) that the assistant should adopt when responding to queries? → The assistant should adopt a formal tone to maintain professionalism and clarity.
- Assumed: Should the assistant provide step-by-step instructions for setting up the VPN, or just direct the user to the relevant documentation? → The assistant should direct the user to the relevant documentation for step-by-step instructions.
- Assumed: Are there any additional topics that the assistant should be prepared to answer, beyond the listed must-answer topics? → The assistant should not address topics outside the scope of VPN setup, password resets, laptop hardware replacement, and software license requests.
- Assumed: How should the assistant handle requests that fall between the must-answer and must-refuse categories (e.g., general IT advice)? → The assistant should politely refuse to address requests that fall outside the scope of the must-answer topics.
- Assumed: What is the expected response time for the assistant to acknowledge receipt of a request and provide a resolution? → The assistant should acknowledge receipt of a request within 15 minutes and provide a resolution within 24 hours, unless otherwise specified.
- Assumed: Is there a specific tone or style (e.g., formal, casual) that the assistant should adopt when responding to queries? → The assistant should adopt a formal tone to maintain professionalism and clarity.
- Assumed: Should the assistant provide step-by-step instructions for setting up the VPN, or just direct the user to the relevant documentation? → The assistant should direct the user to the relevant documentation for step-by-step instructions.
- Assumed: Are there any additional topics that the assistant should be prepared to answer, beyond the listed must-answer topics? → The assistant should not address topics outside the scope of VPN setup, password resets, laptop hardware replacement, and software license requests.
- Assumed: How should the assistant handle requests that fall between the must-answer and must-refuse categories (e.g., general IT advice)? → The assistant should politely refuse to address requests that fall outside the scope of the must-answer topics.
- Assumed: What is the expected response time for the assistant to acknowledge receipt of a request and provide a resolution? → The assistant should acknowledge receipt of a request within 15 minutes and provide a resolution within 24 hours, unless otherwise specified.
- ⚠ GROUNDABILITY GUARD: 'laptop hardware replacement' is not supported by the documents and has been moved to must_refuse_topics. The agent will refuse questions about this topic.
- Generator tool veto: Tool 'current_date' vetoed: Tool 'current_date' rejected: none of its signal keywords ['date', 'today', 'deadline', 'expir', 'effective', 'current date', 'how many days'] found in brief/scope.
- System prompt missing 'cite source file'; auto-appended.
- Evalgen: only generated 11/12 valid answerable cases.
