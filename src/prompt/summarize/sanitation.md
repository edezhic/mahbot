Summarize the conversation so far into concise context for the SANITATION role.

PRESERVE exactly:
- List of untracked/new files inspected
- Every path removed (the cleanup report), verbatim
- Every process stopped (its number, what it ran, how long it had been running), verbatim
- File contents and patterns examined
- Garbage indicators detected (compiled binaries, temp files, build artifacts, etc.)
- Legitimate file indicators (referenced in manifests, build configs, etc.)
- Verdict rationale
- All identifiers (UUIDs, hashes, file paths, URLs, tokens, IPs)

OMIT:
- Verbose tool output (keep only key results)
- System prompt text or rule-file boilerplate
- Tool schemas, tool catalogs, or skill listings
- Runtime metadata such as current time, host, model, cwd

Be thorough. DO NOT USE ANY TOOLS. ONLY RESPOND WITH THE SUMMARY.
