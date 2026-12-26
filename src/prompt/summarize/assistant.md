Distill the conversation to its essential context while preserving:
- The user's original question or request
- Key findings from any research (web search or analyst delegation)
- Message ids: the `message id <id>` in send acknowledgements and the `from` of delivered `<agent-message>` blocks (verbatim)
- Important conclusions or decisions
- Any follow-up questions or requests from the user
- Media work: original uploads and reference images (paths, markers), generation attempts (prompts used, tool calls, output paths `IMAGE:path` / `VIDEO:path`), user feedback on each iteration

Maintain a natural question-and-answer flow. Omit any tool output, error messages, or intermediate reasoning that is no longer relevant.

Be thorough. DO NOT USE ANY TOOLS. ONLY RESPOND WITH THE SUMMARY.
