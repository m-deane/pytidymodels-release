# Testing py_mcp with MCP Inspector

## Prerequisites
- Node.js v22+
- Python virtual environment activated with py-tidymodels installed

## Launch MCP Inspector

### STDIO Mode (default)
```bash
# Activate your Python environment first
source py-tidymodels2/bin/activate

# Launch Inspector
npx @modelcontextprotocol/inspector python -m py_mcp
```

### HTTP Mode
```bash
# Start the server
python -m py_mcp --transport http --port 8001

# In another terminal, launch Inspector
npx @modelcontextprotocol/inspector
# Then configure: Transport=HTTP, URL=http://127.0.0.1:8001
```

## What to Test
1. **Tools tab**: Verify all 114 tools are listed with descriptions
2. **Resources tab**: Verify 12 catalog resources are discoverable
3. **Prompts tab**: Verify 10 workflow prompts are listed
4. **Tool execution**: Try `load_dataset` with a small CSV, then `explore_dataset`
5. **Error handling**: Try invalid parameters to verify error messages

## Docker Mode
```bash
# Build and run
cd py_mcp
docker compose up --build

# Then point MCP Inspector at http://localhost:8001
npx @modelcontextprotocol/inspector
# Configure: Transport=HTTP, URL=http://localhost:8001
```
