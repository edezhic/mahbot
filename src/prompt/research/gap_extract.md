A research team has gathered evidence toward the question below. Produce the current gap list — the specific missing claims a fresh analyst could still hunt for.

# Original Question

{{question}}

# Research Plan

The plan below is 0-indexed — item 0 is the first sub-question.

{{plan}}

# Accumulated Evidence

{{evidence}}

Produce a JSON gap list:
{"gaps": [{"type": "unanswered|partially_answered|contradictory|low_evidence", "item": "<the specific missing claim or unanswered aspect>", "traces_to": 0}]}

Rules:
- item must name the missing claim concretely — something a fresh analyst could hunt for.
- traces_to is the 0-based index into the plan above; it MUST reference an existing item (0 to N-1, where N is the plan's item count).
- type: unanswered = no evidence found; partially_answered = only weak or indirect evidence; contradictory = sources disagree; low_evidence = thin or single-source evidence.
