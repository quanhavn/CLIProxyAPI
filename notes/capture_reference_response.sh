#!/bin/bash
# Test script to capture cursor-claude-connector response format for tool calls
# This sends a simple request - the model should decide to use tools

# Load from .env file
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
if [ -f "$PROJECT_DIR/.env" ]; then
    export $(grep -v '^#' "$PROJECT_DIR/.env" | xargs)
fi

PROXY_URL="https://${NGROK_DOMAIN}/v1/chat/completions"
API_KEY="${CLIPROXYAPI_KEY:-test-api-key}"
OUTPUT_FILE="notes/reference_tool_call_response.json"

echo "=== Capturing Tool Call Response from cursor-claude-connector ==="
echo "Sending request to: $PROXY_URL"
echo ""

# Simple request that should trigger tool usage
# Using Claude model without thinking suffix to avoid temperature issues
curl -s -X POST "$PROXY_URL" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "model": "claude-sonnet-4-20250514",
    "stream": true,
    "max_tokens": 4096,
    "messages": [
      {
        "role": "user", 
        "content": "What files are in the current directory? Please list them."
      }
    ]
  }' | tee "$OUTPUT_FILE"

echo ""
echo ""
echo "=== Response saved to $OUTPUT_FILE ==="
