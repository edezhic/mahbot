A research team is answering the question below. Review what has been collected on its agenda and decide what else still needs researching.

# Original Question

{{question}}

# Agenda

{{agenda}}

Produce a JSON object only:
{"follow_ups": [{"id": <existing id>|null, "question": "...", "worker": true|false}]}

Rules:
- Produce 0–3 follow-ups. An empty list means the agenda already answers the question.
- id: an existing question id reopens that question with refined wording when its findings are weak, contradictory, off-target, or partial — it keeps its earlier findings.
- id: null adds a new question.
- worker: true when answering needs a prototype or experiment in the per-run folder.
- Refine wording; do not repeat a question that is already well answered.
Output ONLY the JSON object. Do NOT call any tools.
