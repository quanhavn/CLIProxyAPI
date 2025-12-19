#!/bin/bash
# Test script to capture cursor-claude-connector response format for tool calls
# This sends a simple request - the model should decide to use tools

PROXY_URL="https://sensitive-cheryle-unwillfully.ngrok-free.dev/v1/chat/completions"
API_KEY="muhsinun-api-key"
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
