Based on your research above, provide your findings as a JSON object only:

{"answered": true, "findings": [{"text": "<finding>", "source": "<primary source URL or file path>"}], "note": ""}

Rules:
- findings: only facts you actually found in real sources you read. Each finding must name its source.
- Never include recommendations or derived conclusions.
- answered: true only when the findings answer the question; when true, at least one finding must have non-empty text and a non-empty source.
- note: what is missing when the question is not answered; empty when answered.
Output ONLY the JSON object. Do NOT call any tools.
