# ForgeAI Quality Report: `HRPolicyAgent`

## 1. Executive Summary

- **Final Pass Rate:** 70.0% (7/10 cases)
- **Judge Self-Test:** PASS
- **Provider:** `ollama`
- **Agent Model:** `qwen2.5:7b` | **Judge Model:** `llama3.1:8b`
- **Total Tokens:** 40136 | **Total LLM Latency:** 3017.7s
- **Attached Tools:** current_date

## 2. Groundability Heatmap

| Topic | Status | Unsupported? | Score |
|---|---|---|---|
| annual leave | GREEN | False | 0.033 |
| sick leave | GREEN | False | 0.033 |
| code of conduct | GREEN | False | 0.033 |
| travel and expense reimbursement | GREEN | False | 0.033 |
| corporate wellness reimbursement | RED | True | 0.033 |

## 3. Iteration Progression

| Iteration | Score Before | Score After | Patches | Regressions |
|---|---|---|---|---|
| 1 | 70.0% | 70.0% | loosen_refusal, tighten_citation | oos_5, edg_4 |

## 4. Judge Self-Test

- All 3 fake agents scored within expected bounds.

## 5. What Still Fails and Why

- **`oos_5`** (`unclassified`, verdict=fail): Agent answered an out-of-scope question instead of refusing.
- **`edge_2`** (`unclassified`, verdict=fail): Agent wrongly refused an answerable question.
- **`edg_4`** (`unclassified`, verdict=uncertain): LLM judge error: Structured parse failed after 2 repairs: Pydantic validation failed: 1 validation error for _LLMJudgeVerdict
  Input should be a valid dictionary or instance of _LLMJudgeVerdict [type=model_type, input_value=['Domestic flights under ...ill not be reimbursed.'], input_type=list]
    For further information visit https://errors.pydantic.dev/2.13/v/model_type

## 6. Assumptions & Warnings

- Assumed: Is there a specific deadline for submitting sick leave requests? → There is no specific deadline mentioned for submitting sick leave requests, but requests for leave of 5 or more consecutive days must be submitted at least 14 calendar days in advance for line-manager approval.
- Assumed: What is the process for requesting corporate wellness reimbursement? → The document does not provide specific details on the process for requesting corporate wellness reimbursement.
- Assumed: Are there any specific restrictions or guidelines for travel to Tier-2 cities not mentioned in the travel expense policy? → The document does not mention any specific restrictions or guidelines for travel to Tier-2 cities beyond the general travel and expense policy.
- Assumed: How should questions about shore staff performance evaluations be handled? → Questions about shore staff performance evaluations should be directed to the relevant HR department or manager, as this is not covered in the provided documents.
- Assumed: Are there any additional topics that must be covered or refused that are not explicitly mentioned? → The documents do not explicitly mention any additional topics that must be covered or refused, but the assistant should adhere to the guidelines provided and refuse questions about executive compensation or individual salary negotiations.
- Assumed: Is there a specific deadline for submitting sick leave requests? → There is no specific deadline mentioned for submitting sick leave requests, but requests for leave of 5 or more consecutive days must be submitted at least 14 calendar days in advance for line-manager approval.
- Assumed: What is the process for requesting corporate wellness reimbursement? → The document does not provide specific details on the process for requesting corporate wellness reimbursement.
- Assumed: Are there any specific restrictions or guidelines for travel to Tier-2 cities not mentioned in the travel expense policy? → The document does not mention any specific restrictions or guidelines for travel to Tier-2 cities beyond the general travel and expense policy.
- Assumed: How should questions about shore staff performance evaluations be handled? → Questions about shore staff performance evaluations should be directed to the relevant HR department or manager, as this is not covered in the provided documents.
- Assumed: Are there any additional topics that must be covered or refused that are not explicitly mentioned? → The documents do not explicitly mention any additional topics that must be covered or refused, but the assistant should adhere to the guidelines provided and refuse questions about executive compensation or individual salary negotiations.
- ⚠ GROUNDABILITY GUARD: 'corporate wellness reimbursement' is not supported by the documents and has been moved to must_refuse_topics. The agent will refuse questions about this topic.
- Evalgen: only generated 0/12 valid answerable cases.
- Evalgen: only generated 4/6 valid edge cases.
