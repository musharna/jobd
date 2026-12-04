- **`jobd-mcp` serves a `submit-jobs` Agent Skill over MCP.** Clients that
  support the skills extension (`io.modelcontextprotocol/skills`, protocol
  2026-07-28; Claude Code 2.1.331+) list it as `jobd:submit-jobs`: how to size
  VRAM and CPU requests, choose `cwd`, keep a long job alive under the idle
  watchdog, and read terminal states. Older clients see only the tools.
