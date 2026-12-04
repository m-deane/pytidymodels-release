---
name: mcp_host_usage
description: Allow a catalog call that names a tool and a limit from 1 to 500.
---

# MCP host usage

A host calls catalog tools and reader tools with plain JSON. `host_guard` allows the call when `tool` is a non-empty string and `limit` is an integer from 1 to 500.

Refuse a callable, including a live function, a secret key, and any Ask Omega token. The guard does not look up a model id. Neither the allowed call nor the refused call fits a model.
