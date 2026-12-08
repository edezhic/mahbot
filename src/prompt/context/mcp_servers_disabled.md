<mcp-servers>
MCP servers are configured here, but every one of them is disabled: {{servers}}.

A disabled connection is neither started nor reachable. Use `mahbot mcp enable --server <name>` to turn one back on; the session-start list above changes at the next session or compaction, and until then `mcp` `describe` with the server and no tool name lists it directly.
</mcp-servers>