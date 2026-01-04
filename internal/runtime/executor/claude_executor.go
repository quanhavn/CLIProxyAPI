package executor

import (
	"bufio"
	"bytes"
	"compress/flate"
	"compress/gzip"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/andybalholm/brotli"
	"github.com/klauspost/compress/zstd"
	claudeauth "github.com/router-for-me/CLIProxyAPI/v6/internal/auth/claude"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/cache"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/config"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/misc"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/registry"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/util"
	cliproxyauth "github.com/router-for-me/CLIProxyAPI/v6/sdk/cliproxy/auth"
	cliproxyexecutor "github.com/router-for-me/CLIProxyAPI/v6/sdk/cliproxy/executor"
	sdktranslator "github.com/router-for-me/CLIProxyAPI/v6/sdk/translator"
	log "github.com/sirupsen/logrus"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/gin-gonic/gin"
)

// ClaudeExecutor is a stateless executor for Anthropic Claude over the messages API.
// If api_key is unavailable on auth, it falls back to legacy via ClientAdapter.
type ClaudeExecutor struct {
	cfg           *config.Config
	thinkingCache *cache.ThinkingCache
}

func NewClaudeExecutor(cfg *config.Config) *ClaudeExecutor {
	// Initialize thinking cache if configured
	thinkingCache, err := cache.NewThinkingCache(cfg.ThinkingCache)
	if err != nil {
		log.Warnf("[CLAUDE-EXECUTOR] Failed to initialize thinking cache: %v", err)
	}
	return &ClaudeExecutor{cfg: cfg, thinkingCache: thinkingCache}
}

func (e *ClaudeExecutor) Identifier() string { return "claude" }

// enableToolLoopThinkingCache controls whether we use the thinking cache to inject
// cached thinking blocks in tool loops. When disabled, we fallback to disabling thinking.
// Set to true to enable cached thinking blocks across tool loops.
const enableToolLoopThinkingCache = true

func (e *ClaudeExecutor) PrepareRequest(_ *http.Request, _ *cliproxyauth.Auth) error { return nil }

func (e *ClaudeExecutor) Execute(ctx context.Context, auth *cliproxyauth.Auth, req cliproxyexecutor.Request, opts cliproxyexecutor.Options) (resp cliproxyexecutor.Response, err error) {
	apiKey, baseURL := claudeCreds(auth)

	if baseURL == "" {
		baseURL = "https://api.anthropic.com"
	}
	reporter := newUsageReporter(ctx, e.Identifier(), req.Model, auth)
	defer reporter.trackFailure(ctx, &err)
	from := opts.SourceFormat
	to := sdktranslator.FromString("claude")
	// Use streaming translation to preserve function calling, except for claude.
	stream := from != to
	body := sdktranslator.TranslateRequest(from, to, req.Model, bytes.Clone(req.Payload), stream)
	upstreamModel := util.ResolveOriginalModel(req.Model, req.Metadata)
	if upstreamModel == "" {
		upstreamModel = req.Model
	}
	if modelOverride := e.resolveUpstreamModel(upstreamModel, auth); modelOverride != "" {
		upstreamModel = modelOverride
	} else if !strings.EqualFold(upstreamModel, req.Model) {
		if modelOverride := e.resolveUpstreamModel(req.Model, auth); modelOverride != "" {
			upstreamModel = modelOverride
		}
	}
	body, _ = sjson.SetBytes(body, "model", upstreamModel)
	// Inject thinking config based on model metadata for thinking variants
	body = e.injectThinkingConfig(req.Model, req.Metadata, body)

	if !strings.HasPrefix(upstreamModel, "claude-3-5-haiku") {
		body = checkSystemInstructions(body)
	}
	body = applyPayloadConfig(e.cfg, req.Model, body)

	// Ensure max_tokens > thinking.budget_tokens when thinking is enabled
	body = ensureMaxTokensForThinking(req.Model, body)

	// Log thinking state before potential disable
	thinkingBefore := gjson.GetBytes(body, "thinking.type").String()
	if thinkingBefore == "enabled" {
		fmt.Printf("[CLAUDE-EXECUTOR] THINKING: ENABLED (budget=%d) for model=%s\n",
			gjson.GetBytes(body, "thinking.budget_tokens").Int(), req.Model)
	} else {
		fmt.Printf("[CLAUDE-EXECUTOR] THINKING: NOT ENABLED for model=%s\n", req.Model)
	}

	// Handle thinking in tool loops (inject cached blocks or disable thinking)
	// (Claude requires thinking blocks before tool_use in assistant messages)
	// Save original messages BEFORE modification for cache key generation
	originalMessagesForCacheNonStream := gjson.GetBytes(body, "messages").Raw
	if enableToolLoopThinkingCache {
		body = e.handleToolLoopThinking(body)
	}

	// Log if thinking was disabled by tool loop detection
	thinkingAfter := gjson.GetBytes(body, "thinking.type").String()
	if thinkingBefore == "enabled" && thinkingAfter != "enabled" {
		fmt.Printf("[CLAUDE-EXECUTOR] THINKING: DISABLED (tool loop detected - missing thinking blocks)\n")
	}

	// Extract betas from body and convert to header
	var extraBetas []string
	extraBetas, body = extractAndRemoveBetas(body)

	url := fmt.Sprintf("%s/v1/messages?beta=true", baseURL)
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return resp, err
	}
	applyClaudeHeaders(httpReq, auth, apiKey, false, extraBetas)
	var authID, authLabel, authType, authValue string
	if auth != nil {
		authID = auth.ID
		authLabel = auth.Label
		authType, authValue = auth.AccountInfo()
	}
	recordAPIRequest(ctx, e.cfg, upstreamRequestLog{
		URL:       url,
		Method:    http.MethodPost,
		Headers:   httpReq.Header.Clone(),
		Body:      body,
		Provider:  e.Identifier(),
		AuthID:    authID,
		AuthLabel: authLabel,
		AuthType:  authType,
		AuthValue: authValue,
	})

	httpClient := newProxyAwareHTTPClient(ctx, e.cfg, auth, 0)
	httpResp, err := httpClient.Do(httpReq)
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		return resp, err
	}
	recordAPIResponseMetadata(ctx, e.cfg, httpResp.StatusCode, httpResp.Header.Clone())
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		b, _ := io.ReadAll(httpResp.Body)
		appendAPIResponseChunk(ctx, e.cfg, b)
		log.Debugf("request error, error status: %d, error body: %s", httpResp.StatusCode, summarizeErrorBody(httpResp.Header.Get("Content-Type"), b))
		err = statusErr{code: httpResp.StatusCode, msg: string(b)}
		if errClose := httpResp.Body.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
		return resp, err
	}
	decodedBody, err := decodeResponseBody(httpResp.Body, httpResp.Header.Get("Content-Encoding"))
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		if errClose := httpResp.Body.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
		return resp, err
	}
	defer func() {
		if errClose := decodedBody.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
	}()
	data, err := io.ReadAll(decodedBody)
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		return resp, err
	}
	appendAPIResponseChunk(ctx, e.cfg, data)
	if stream {
		lines := bytes.Split(data, []byte("\n"))
		for _, line := range lines {
			if detail, ok := parseClaudeStreamUsage(line); ok {
				reporter.publish(ctx, detail)
			}
		}
	} else {
		reporter.publish(ctx, parseClaudeUsage(data))
	}

	// Cache thinking blocks from response for future tool loop requests
	// Use original messages (before any injection) for consistent cache key
	e.cacheThinkingFromResponseWithMessages(data, originalMessagesForCacheNonStream)

	var param any
	out := sdktranslator.TranslateNonStream(ctx, to, from, req.Model, bytes.Clone(opts.OriginalRequest), body, data, &param)
	resp = cliproxyexecutor.Response{Payload: []byte(out)}
	return resp, nil
}

func (e *ClaudeExecutor) ExecuteStream(ctx context.Context, auth *cliproxyauth.Auth, req cliproxyexecutor.Request, opts cliproxyexecutor.Options) (stream <-chan cliproxyexecutor.StreamChunk, err error) {
	apiKey, baseURL := claudeCreds(auth)

	if baseURL == "" {
		baseURL = "https://api.anthropic.com"
	}
	reporter := newUsageReporter(ctx, e.Identifier(), req.Model, auth)
	defer reporter.trackFailure(ctx, &err)
	from := opts.SourceFormat
	to := sdktranslator.FromString("claude")
	body := sdktranslator.TranslateRequest(from, to, req.Model, bytes.Clone(req.Payload), true)
	upstreamModel := util.ResolveOriginalModel(req.Model, req.Metadata)
	if upstreamModel == "" {
		upstreamModel = req.Model
	}
	if modelOverride := e.resolveUpstreamModel(upstreamModel, auth); modelOverride != "" {
		upstreamModel = modelOverride
	} else if !strings.EqualFold(upstreamModel, req.Model) {
		if modelOverride := e.resolveUpstreamModel(req.Model, auth); modelOverride != "" {
			upstreamModel = modelOverride
		}
	}
	body, _ = sjson.SetBytes(body, "model", upstreamModel)
	// Inject thinking config based on model metadata for thinking variants
	body = e.injectThinkingConfig(req.Model, req.Metadata, body)
	body = checkSystemInstructions(body)
	body = applyPayloadConfig(e.cfg, req.Model, body)

	// Ensure max_tokens > thinking.budget_tokens when thinking is enabled
	body = ensureMaxTokensForThinking(req.Model, body)

	// Log thinking state before potential disable
	thinkingBefore := gjson.GetBytes(body, "thinking.type").String()
	if thinkingBefore == "enabled" {
		fmt.Printf("[CLAUDE-EXECUTOR-STREAM] THINKING: ENABLED (budget=%d) for model=%s\n",
			gjson.GetBytes(body, "thinking.budget_tokens").Int(), req.Model)
	} else {
		fmt.Printf("[CLAUDE-EXECUTOR-STREAM] THINKING: NOT ENABLED for model=%s\n", req.Model)
	}

	// Handle thinking in tool loops (inject cached blocks or disable thinking)
	// (Claude requires thinking blocks before tool_use in assistant messages)
	// Save original messages BEFORE modification for cache key generation
	originalMessagesForCache := gjson.GetBytes(body, "messages").Raw
	if enableToolLoopThinkingCache {
		body = e.handleToolLoopThinking(body)
	}

	// Log if thinking was disabled by tool loop detection
	thinkingAfter := gjson.GetBytes(body, "thinking.type").String()
	if thinkingBefore == "enabled" && thinkingAfter != "enabled" {
		fmt.Printf("[CLAUDE-EXECUTOR-STREAM] THINKING: DISABLED (tool loop detected - missing thinking blocks)\n")
	}

	// Extract betas from body and convert to header
	var extraBetas []string
	extraBetas, body = extractAndRemoveBetas(body)

	url := fmt.Sprintf("%s/v1/messages?beta=true", baseURL)
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	applyClaudeHeaders(httpReq, auth, apiKey, true, extraBetas)
	var authID, authLabel, authType, authValue string
	if auth != nil {
		authID = auth.ID
		authLabel = auth.Label
		authType, authValue = auth.AccountInfo()
	}
	recordAPIRequest(ctx, e.cfg, upstreamRequestLog{
		URL:       url,
		Method:    http.MethodPost,
		Headers:   httpReq.Header.Clone(),
		Body:      body,
		Provider:  e.Identifier(),
		AuthID:    authID,
		AuthLabel: authLabel,
		AuthType:  authType,
		AuthValue: authValue,
	})

	httpClient := newProxyAwareHTTPClient(ctx, e.cfg, auth, 0)
	httpResp, err := httpClient.Do(httpReq)
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		return nil, err
	}
	recordAPIResponseMetadata(ctx, e.cfg, httpResp.StatusCode, httpResp.Header.Clone())
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		b, _ := io.ReadAll(httpResp.Body)
		appendAPIResponseChunk(ctx, e.cfg, b)
		log.Debugf("request error, error status: %d, error body: %s", httpResp.StatusCode, summarizeErrorBody(httpResp.Header.Get("Content-Type"), b))
		if errClose := httpResp.Body.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
		err = statusErr{code: httpResp.StatusCode, msg: string(b)}
		return nil, err
	}
	decodedBody, err := decodeResponseBody(httpResp.Body, httpResp.Header.Get("Content-Encoding"))
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		if errClose := httpResp.Body.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
		return nil, err
	}
	out := make(chan cliproxyexecutor.StreamChunk)
	stream = out
	go func() {
		defer close(out)
		defer func() {
			if errClose := decodedBody.Close(); errClose != nil {
				log.Errorf("response body close error: %v", errClose)
			}
		}()

		// If from == to (Claude → Claude), directly forward the SSE stream without translation
		if from == to {
			scanner := bufio.NewScanner(decodedBody)
			scanner.Buffer(nil, 52_428_800) // 50MB
			for scanner.Scan() {
				line := scanner.Bytes()
				appendAPIResponseChunk(ctx, e.cfg, line)
				if detail, ok := parseClaudeStreamUsage(line); ok {
					reporter.publish(ctx, detail)
				}
				// Forward the line as-is to preserve SSE format
				cloned := make([]byte, len(line)+1)
				copy(cloned, line)
				cloned[len(line)] = '\n'
				out <- cliproxyexecutor.StreamChunk{Payload: cloned}
			}
			if errScan := scanner.Err(); errScan != nil {
				recordAPIResponseError(ctx, e.cfg, errScan)
				reporter.publishFailure(ctx)
				out <- cliproxyexecutor.StreamChunk{Err: errScan}
			}
			return
		}

		// For other formats, use translation
		scanner := bufio.NewScanner(decodedBody)
		scanner.Buffer(nil, 52_428_800) // 50MB
		var param any

		// Accumulate thinking content for caching
		var thinkingAccum strings.Builder
		var thinkingSignature string
		inThinking := false
		var pendingThinkingBlock string

		for scanner.Scan() {
			line := scanner.Bytes()
			appendAPIResponseChunk(ctx, e.cfg, line)
			if detail, ok := parseClaudeStreamUsage(line); ok {
				reporter.publish(ctx, detail)
			}

			// Track thinking content from streaming events for caching
			if e.thinkingCache != nil && bytes.HasPrefix(line, []byte("data:")) {
				eventData := bytes.TrimSpace(line[5:]) // Strip "data:" prefix and whitespace
				eventType := gjson.GetBytes(eventData, "type").String()

				switch eventType {
				case "content_block_start":
					blockType := gjson.GetBytes(eventData, "content_block.type").String()
					if blockType == "thinking" {
						inThinking = true
						thinkingAccum.Reset()
					}
				case "content_block_delta":
					if inThinking {
						deltaType := gjson.GetBytes(eventData, "delta.type").String()
						if deltaType == "thinking_delta" {
							thinking := gjson.GetBytes(eventData, "delta.thinking").String()
							thinkingAccum.WriteString(thinking)
						} else if deltaType == "signature_delta" {
							thinkingSignature = gjson.GetBytes(eventData, "delta.signature").String()
						}
					}
				case "content_block_stop":
					if inThinking && thinkingAccum.Len() > 0 {
						// Store thinking block, but don't cache yet - wait for tool_use detection
						pendingThinkingBlock = fmt.Sprintf(`{"type":"thinking","thinking":%q,"signature":%q}`,
							thinkingAccum.String(), thinkingSignature)
						inThinking = false
					}
				case "message_stop":
					// Only cache if there was a tool_use in this response
					if pendingThinkingBlock != "" {
						// Cache thinking for ALL responses (not just tool_use)
						// This allows injecting into all assistants on future tool loop requests
						e.cacheThinkingFromStreamAccumWithMessages(originalMessagesForCache, []byte(pendingThinkingBlock))
						log.Debugf("[CLAUDE-EXECUTOR-STREAM] Cached thinking block for future use")
					}
				}
			}

			chunks := sdktranslator.TranslateStream(ctx, to, from, req.Model, bytes.Clone(opts.OriginalRequest), body, bytes.Clone(line), &param)
			for i := range chunks {
				out <- cliproxyexecutor.StreamChunk{Payload: []byte(chunks[i])}
			}
		}
		if errScan := scanner.Err(); errScan != nil {
			recordAPIResponseError(ctx, e.cfg, errScan)
			reporter.publishFailure(ctx)
			out <- cliproxyexecutor.StreamChunk{Err: errScan}
		}
	}()
	return stream, nil
}

func (e *ClaudeExecutor) CountTokens(ctx context.Context, auth *cliproxyauth.Auth, req cliproxyexecutor.Request, opts cliproxyexecutor.Options) (cliproxyexecutor.Response, error) {
	apiKey, baseURL := claudeCreds(auth)

	if baseURL == "" {
		baseURL = "https://api.anthropic.com"
	}

	from := opts.SourceFormat
	to := sdktranslator.FromString("claude")
	// Use streaming translation to preserve function calling, except for claude.
	stream := from != to
	body := sdktranslator.TranslateRequest(from, to, req.Model, bytes.Clone(req.Payload), stream)
	upstreamModel := util.ResolveOriginalModel(req.Model, req.Metadata)
	if upstreamModel == "" {
		upstreamModel = req.Model
	}
	if modelOverride := e.resolveUpstreamModel(upstreamModel, auth); modelOverride != "" {
		upstreamModel = modelOverride
	} else if !strings.EqualFold(upstreamModel, req.Model) {
		if modelOverride := e.resolveUpstreamModel(req.Model, auth); modelOverride != "" {
			upstreamModel = modelOverride
		}
	}
	body, _ = sjson.SetBytes(body, "model", upstreamModel)

	if !strings.HasPrefix(upstreamModel, "claude-3-5-haiku") {
		body = checkSystemInstructions(body)
	}

	// Extract betas from body and convert to header (for count_tokens too)
	var extraBetas []string
	extraBetas, body = extractAndRemoveBetas(body)

	url := fmt.Sprintf("%s/v1/messages/count_tokens?beta=true", baseURL)
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return cliproxyexecutor.Response{}, err
	}
	applyClaudeHeaders(httpReq, auth, apiKey, false, extraBetas)
	var authID, authLabel, authType, authValue string
	if auth != nil {
		authID = auth.ID
		authLabel = auth.Label
		authType, authValue = auth.AccountInfo()
	}
	recordAPIRequest(ctx, e.cfg, upstreamRequestLog{
		URL:       url,
		Method:    http.MethodPost,
		Headers:   httpReq.Header.Clone(),
		Body:      body,
		Provider:  e.Identifier(),
		AuthID:    authID,
		AuthLabel: authLabel,
		AuthType:  authType,
		AuthValue: authValue,
	})

	httpClient := newProxyAwareHTTPClient(ctx, e.cfg, auth, 0)
	resp, err := httpClient.Do(httpReq)
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		return cliproxyexecutor.Response{}, err
	}
	recordAPIResponseMetadata(ctx, e.cfg, resp.StatusCode, resp.Header.Clone())
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(resp.Body)
		appendAPIResponseChunk(ctx, e.cfg, b)
		if errClose := resp.Body.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
		return cliproxyexecutor.Response{}, statusErr{code: resp.StatusCode, msg: string(b)}
	}
	decodedBody, err := decodeResponseBody(resp.Body, resp.Header.Get("Content-Encoding"))
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		if errClose := resp.Body.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
		return cliproxyexecutor.Response{}, err
	}
	defer func() {
		if errClose := decodedBody.Close(); errClose != nil {
			log.Errorf("response body close error: %v", errClose)
		}
	}()
	data, err := io.ReadAll(decodedBody)
	if err != nil {
		recordAPIResponseError(ctx, e.cfg, err)
		return cliproxyexecutor.Response{}, err
	}
	appendAPIResponseChunk(ctx, e.cfg, data)
	count := gjson.GetBytes(data, "input_tokens").Int()
	out := sdktranslator.TranslateTokenCount(ctx, to, from, count, data)
	return cliproxyexecutor.Response{Payload: []byte(out)}, nil
}

func (e *ClaudeExecutor) Refresh(ctx context.Context, auth *cliproxyauth.Auth) (*cliproxyauth.Auth, error) {
	log.Debugf("claude executor: refresh called")
	if auth == nil {
		return nil, fmt.Errorf("claude executor: auth is nil")
	}
	var refreshToken string
	if auth.Metadata != nil {
		if v, ok := auth.Metadata["refresh_token"].(string); ok && v != "" {
			refreshToken = v
		}
	}
	if refreshToken == "" {
		return auth, nil
	}
	svc := claudeauth.NewClaudeAuth(e.cfg)
	td, err := svc.RefreshTokens(ctx, refreshToken)
	if err != nil {
		return nil, err
	}
	if auth.Metadata == nil {
		auth.Metadata = make(map[string]any)
	}
	auth.Metadata["access_token"] = td.AccessToken
	if td.RefreshToken != "" {
		auth.Metadata["refresh_token"] = td.RefreshToken
	}
	auth.Metadata["email"] = td.Email
	auth.Metadata["expired"] = td.Expire
	auth.Metadata["type"] = "claude"
	now := time.Now().Format(time.RFC3339)
	auth.Metadata["last_refresh"] = now
	return auth, nil
}

// extractAndRemoveBetas extracts the "betas" array from the body and removes it.
// Returns the extracted betas as a string slice and the modified body.
func extractAndRemoveBetas(body []byte) ([]string, []byte) {
	betasResult := gjson.GetBytes(body, "betas")
	if !betasResult.Exists() {
		return nil, body
	}
	var betas []string
	if betasResult.IsArray() {
		for _, item := range betasResult.Array() {
			if s := strings.TrimSpace(item.String()); s != "" {
				betas = append(betas, s)
			}
		}
	} else if s := strings.TrimSpace(betasResult.String()); s != "" {
		betas = append(betas, s)
	}
	body, _ = sjson.DeleteBytes(body, "betas")
	return betas, body
}

// injectThinkingConfig adds thinking configuration based on metadata using the unified flow.
// It uses util.ResolveClaudeThinkingConfig which internally calls ResolveThinkingConfigFromMetadata
// and NormalizeThinkingBudget, ensuring consistency with other executors like Gemini.
func (e *ClaudeExecutor) injectThinkingConfig(modelName string, metadata map[string]any, body []byte) []byte {
	budget, ok := util.ResolveClaudeThinkingConfig(modelName, metadata)
	if !ok {
		return body
	}
	return util.ApplyClaudeThinkingConfig(body, budget)
}

// ensureMaxTokensForThinking ensures max_tokens > thinking.budget_tokens when thinking is enabled.
// Anthropic API requires this constraint; violating it returns a 400 error.
// This function should be called after all thinking configuration is finalized.
// It looks up the model's MaxCompletionTokens from the registry to use as the cap.
func ensureMaxTokensForThinking(modelName string, body []byte) []byte {
	thinkingType := gjson.GetBytes(body, "thinking.type").String()
	if thinkingType != "enabled" {
		return body
	}

	budgetTokens := gjson.GetBytes(body, "thinking.budget_tokens").Int()
	if budgetTokens <= 0 {
		return body
	}

	maxTokens := gjson.GetBytes(body, "max_tokens").Int()

	// Look up the model's max completion tokens from the registry
	maxCompletionTokens := 0
	if modelInfo := registry.GetGlobalRegistry().GetModelInfo(modelName); modelInfo != nil {
		maxCompletionTokens = modelInfo.MaxCompletionTokens
	}

	// Fall back to budget + buffer if registry lookup fails or returns 0
	const fallbackBuffer = 4000
	requiredMaxTokens := budgetTokens + fallbackBuffer
	if maxCompletionTokens > 0 {
		requiredMaxTokens = int64(maxCompletionTokens)
	}

	if maxTokens < requiredMaxTokens {
		body, _ = sjson.SetBytes(body, "max_tokens", requiredMaxTokens)
	}
	return body
}

func (e *ClaudeExecutor) resolveUpstreamModel(alias string, auth *cliproxyauth.Auth) string {
	trimmed := strings.TrimSpace(alias)
	if trimmed == "" {
		return ""
	}

	entry := e.resolveClaudeConfig(auth)
	if entry == nil {
		return ""
	}

	normalizedModel, metadata := util.NormalizeThinkingModel(trimmed)

	// Candidate names to match against configured aliases/names.
	candidates := []string{strings.TrimSpace(normalizedModel)}
	if !strings.EqualFold(normalizedModel, trimmed) {
		candidates = append(candidates, trimmed)
	}
	if original := util.ResolveOriginalModel(normalizedModel, metadata); original != "" && !strings.EqualFold(original, normalizedModel) {
		candidates = append(candidates, original)
	}

	for i := range entry.Models {
		model := entry.Models[i]
		name := strings.TrimSpace(model.Name)
		modelAlias := strings.TrimSpace(model.Alias)

		for _, candidate := range candidates {
			if candidate == "" {
				continue
			}
			if modelAlias != "" && strings.EqualFold(modelAlias, candidate) {
				if name != "" {
					return name
				}
				return candidate
			}
			if name != "" && strings.EqualFold(name, candidate) {
				return name
			}
		}
	}
	return ""
}

func (e *ClaudeExecutor) resolveClaudeConfig(auth *cliproxyauth.Auth) *config.ClaudeKey {
	if auth == nil || e.cfg == nil {
		return nil
	}
	var attrKey, attrBase string
	if auth.Attributes != nil {
		attrKey = strings.TrimSpace(auth.Attributes["api_key"])
		attrBase = strings.TrimSpace(auth.Attributes["base_url"])
	}
	for i := range e.cfg.ClaudeKey {
		entry := &e.cfg.ClaudeKey[i]
		cfgKey := strings.TrimSpace(entry.APIKey)
		cfgBase := strings.TrimSpace(entry.BaseURL)
		if attrKey != "" && attrBase != "" {
			if strings.EqualFold(cfgKey, attrKey) && strings.EqualFold(cfgBase, attrBase) {
				return entry
			}
			continue
		}
		if attrKey != "" && strings.EqualFold(cfgKey, attrKey) {
			if cfgBase == "" || strings.EqualFold(cfgBase, attrBase) {
				return entry
			}
		}
		if attrKey == "" && attrBase != "" && strings.EqualFold(cfgBase, attrBase) {
			return entry
		}
	}
	if attrKey != "" {
		for i := range e.cfg.ClaudeKey {
			entry := &e.cfg.ClaudeKey[i]
			if strings.EqualFold(strings.TrimSpace(entry.APIKey), attrKey) {
				return entry
			}
		}
	}
	return nil
}

type compositeReadCloser struct {
	io.Reader
	closers []func() error
}

func (c *compositeReadCloser) Close() error {
	var firstErr error
	for i := range c.closers {
		if c.closers[i] == nil {
			continue
		}
		if err := c.closers[i](); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func decodeResponseBody(body io.ReadCloser, contentEncoding string) (io.ReadCloser, error) {
	if body == nil {
		return nil, fmt.Errorf("response body is nil")
	}
	if contentEncoding == "" {
		return body, nil
	}
	encodings := strings.Split(contentEncoding, ",")
	for _, raw := range encodings {
		encoding := strings.TrimSpace(strings.ToLower(raw))
		switch encoding {
		case "", "identity":
			continue
		case "gzip":
			gzipReader, err := gzip.NewReader(body)
			if err != nil {
				_ = body.Close()
				return nil, fmt.Errorf("failed to create gzip reader: %w", err)
			}
			return &compositeReadCloser{
				Reader: gzipReader,
				closers: []func() error{
					gzipReader.Close,
					func() error { return body.Close() },
				},
			}, nil
		case "deflate":
			deflateReader := flate.NewReader(body)
			return &compositeReadCloser{
				Reader: deflateReader,
				closers: []func() error{
					deflateReader.Close,
					func() error { return body.Close() },
				},
			}, nil
		case "br":
			return &compositeReadCloser{
				Reader: brotli.NewReader(body),
				closers: []func() error{
					func() error { return body.Close() },
				},
			}, nil
		case "zstd":
			decoder, err := zstd.NewReader(body)
			if err != nil {
				_ = body.Close()
				return nil, fmt.Errorf("failed to create zstd reader: %w", err)
			}
			return &compositeReadCloser{
				Reader: decoder,
				closers: []func() error{
					func() error { decoder.Close(); return nil },
					func() error { return body.Close() },
				},
			}, nil
		default:
			continue
		}
	}
	return body, nil
}

func applyClaudeHeaders(r *http.Request, auth *cliproxyauth.Auth, apiKey string, stream bool, extraBetas []string) {
	r.Header.Set("Authorization", "Bearer "+apiKey)
	r.Header.Set("Content-Type", "application/json")

	var ginHeaders http.Header
	if ginCtx, ok := r.Context().Value("gin").(*gin.Context); ok && ginCtx != nil && ginCtx.Request != nil {
		ginHeaders = ginCtx.Request.Header
	}

	baseBetas := "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
	if val := strings.TrimSpace(ginHeaders.Get("Anthropic-Beta")); val != "" {
		baseBetas = val
		if !strings.Contains(val, "oauth") {
			baseBetas += ",oauth-2025-04-20"
		}
	}

	// Merge extra betas from request body
	if len(extraBetas) > 0 {
		existingSet := make(map[string]bool)
		for _, b := range strings.Split(baseBetas, ",") {
			existingSet[strings.TrimSpace(b)] = true
		}
		for _, beta := range extraBetas {
			beta = strings.TrimSpace(beta)
			if beta != "" && !existingSet[beta] {
				baseBetas += "," + beta
				existingSet[beta] = true
			}
		}
	}
	r.Header.Set("Anthropic-Beta", baseBetas)

	misc.EnsureHeader(r.Header, ginHeaders, "Anthropic-Version", "2023-06-01")
	misc.EnsureHeader(r.Header, ginHeaders, "Anthropic-Dangerous-Direct-Browser-Access", "true")
	misc.EnsureHeader(r.Header, ginHeaders, "X-App", "cli")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Helper-Method", "stream")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Retry-Count", "0")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Runtime-Version", "v24.3.0")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Package-Version", "0.55.1")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Runtime", "node")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Lang", "js")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Arch", "arm64")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Os", "MacOS")
	misc.EnsureHeader(r.Header, ginHeaders, "X-Stainless-Timeout", "60")
	misc.EnsureHeader(r.Header, ginHeaders, "User-Agent", "claude-cli/1.0.83 (external, cli)")
	r.Header.Set("Connection", "keep-alive")
	r.Header.Set("Accept-Encoding", "gzip, deflate, br, zstd")
	if stream {
		r.Header.Set("Accept", "text/event-stream")
	} else {
		r.Header.Set("Accept", "application/json")
	}
	var attrs map[string]string
	if auth != nil {
		attrs = auth.Attributes
	}
	util.ApplyCustomHeadersFromAttrs(r, attrs)
}

func claudeCreds(a *cliproxyauth.Auth) (apiKey, baseURL string) {
	if a == nil {
		return "", ""
	}
	if a.Attributes != nil {
		apiKey = a.Attributes["api_key"]
		baseURL = a.Attributes["base_url"]
	}
	if apiKey == "" && a.Metadata != nil {
		if v, ok := a.Metadata["access_token"].(string); ok {
			apiKey = v
		}
	}
	return
}

func checkSystemInstructions(payload []byte) []byte {
	system := gjson.GetBytes(payload, "system")
	claudeCodeInstructions := `[{"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."}]`
	if system.IsArray() {
		if gjson.GetBytes(payload, "system.0.text").String() != "You are Claude Code, Anthropic's official CLI for Claude." {
			system.ForEach(func(_, part gjson.Result) bool {
				if part.Get("type").String() == "text" {
					claudeCodeInstructions, _ = sjson.SetRaw(claudeCodeInstructions, "-1", part.Raw)
				}
				return true
			})
			payload, _ = sjson.SetRawBytes(payload, "system", []byte(claudeCodeInstructions))
		}
	} else {
		payload, _ = sjson.SetRawBytes(payload, "system", []byte(claudeCodeInstructions))
	}
	return payload
}

// handleToolLoopThinking handles thinking blocks in tool loop scenarios.
// It detects if we're in a tool loop (last user message contains tool_result) and:
// 1. If cached thinking blocks exist, injects them into assistant messages
// 2. If no cache hit, falls back to disabling thinking (to avoid Claude API errors)
// This enables Claude extended thinking to work across tool loops even when
// clients like Cursor don't forward reasoning_content.
func (e *ClaudeExecutor) handleToolLoopThinking(payload []byte) []byte {
	// Check if thinking is enabled
	thinkingType := gjson.GetBytes(payload, "thinking.type").String()
	if thinkingType != "enabled" {
		return payload
	}

	// Check if we're in a tool loop (last user message contains tool_result)
	messages := gjson.GetBytes(payload, "messages")
	if !messages.IsArray() {
		return payload
	}

	// Find the last user message
	var lastUserContent gjson.Result
	messages.ForEach(func(_, msg gjson.Result) bool {
		if msg.Get("role").String() == "user" {
			lastUserContent = msg.Get("content")
		}
		return true
	})

	if !lastUserContent.IsArray() {
		return payload
	}

	// Check if last user message contains tool_result
	isInsideToolLoop := false
	lastUserContent.ForEach(func(_, block gjson.Result) bool {
		if block.Get("type").String() == "tool_result" {
			isInsideToolLoop = true
			return false // stop iteration
		}
		return true
	})

	if !isInsideToolLoop {
		return payload
	}

	// We're in a tool loop - check if assistant messages have thinking blocks
	// Claude requires: if ANY assistant has thinking, ALL must have thinking first
	// Track all assistants that lack thinking blocks
	var assistantsWithoutThinking []int

	msgArray := messages.Array()
	for i, msg := range msgArray {
		if msg.Get("role").String() != "assistant" {
			continue
		}

		content := msg.Get("content")
		if !content.IsArray() {
			continue
		}

		hasThinking := false
		content.ForEach(func(_, block gjson.Result) bool {
			blockType := block.Get("type").String()
			if blockType == "thinking" || blockType == "redacted_thinking" {
				hasThinking = true
				return false // stop
			}
			return true
		})

		if !hasThinking {
			assistantsWithoutThinking = append(assistantsWithoutThinking, i)
		}
	}

	// If all assistant messages already have thinking, no action needed
	if len(assistantsWithoutThinking) == 0 {
		return payload
	}

	// Try to inject cached thinking into ALL assistants that lack it
	// For each assistant at index I, the cache key = hash(messages[0:I])
	if e.thinkingCache == nil {
		// Can't inject without cache, disable thinking
		fmt.Printf("[THINKING-CACHE] SKIP: no cache available - disabling thinking\n")
		payload, _ = sjson.DeleteBytes(payload, "thinking")
		return payload
	}

	allInjected := true
	for _, assistantIdx := range assistantsWithoutThinking {
		// Generate stable cache key using message count + assistant index + user text content
		// This is stable across JSON formatting variations between Cursor requests
		convID := cache.GenerateStableConversationID([]byte(messages.Raw), assistantIdx)

		if cachedThinking, found := e.thinkingCache.Get(convID); found {
			// Parse the cached thinking block
			thinkingBlock := gjson.ParseBytes(cachedThinking)
			if thinkingBlock.Exists() {
				// Inject thinking block at the beginning of this assistant's content
				assistantPath := fmt.Sprintf("messages.%d.content", assistantIdx)
				existingContent := gjson.GetBytes(payload, assistantPath)
				if existingContent.IsArray() {
					// Prepend thinking block to content array
					newContent := "[" + thinkingBlock.Raw + "," + existingContent.Raw[1:]
					payload, _ = sjson.SetRawBytes(payload, assistantPath, []byte(newContent))
					fmt.Printf("[THINKING-CACHE] INJECT: msg[%d] conversation=%s size=%d bytes\n", assistantIdx, convID[:8], len(cachedThinking))
				} else {
					fmt.Printf("[THINKING-CACHE] MISS: msg[%d] conversation=%s - content not array\n", assistantIdx, convID[:8])
					allInjected = false
				}
			} else {
				fmt.Printf("[THINKING-CACHE] MISS: msg[%d] conversation=%s - invalid cached block\n", assistantIdx, convID[:8])
				allInjected = false
			}
		} else {
			fmt.Printf("[THINKING-CACHE] MISS: msg[%d] conversation=%s - not in cache\n", assistantIdx, convID[:8])
			allInjected = false
		}
	}

	if allInjected {
		// Successfully injected into all assistants
		return payload
	}

	// Failed to inject into some assistants - disable thinking to avoid API error
	fmt.Printf("[THINKING-CACHE] FALLBACK: could not inject into all assistants - disabling thinking\n")
	payload, _ = sjson.DeleteBytes(payload, "thinking")
	return payload
}

// cacheThinkingFromResponse extracts and caches thinking blocks from a Claude response.
// This is called after receiving a response to cache thinking for future tool loop requests.
func (e *ClaudeExecutor) cacheThinkingFromResponse(responseBody []byte, requestPayload []byte) {
	if e.thinkingCache == nil {
		return
	}

	// Extract thinking block from response content
	content := gjson.GetBytes(responseBody, "content")
	if !content.IsArray() {
		return
	}

	var thinkingBlock gjson.Result
	content.ForEach(func(_, block gjson.Result) bool {
		blockType := block.Get("type").String()
		if blockType == "thinking" || blockType == "redacted_thinking" {
			thinkingBlock = block
			return false // stop, found it
		}
		return true
	})

	if !thinkingBlock.Exists() {
		return // No thinking block in response
	}

	// Generate conversation ID from request messages
	messages := gjson.GetBytes(requestPayload, "messages")
	if !messages.Exists() {
		return
	}

	convID := cache.GenerateConversationID([]byte(messages.Raw))
	e.thinkingCache.Set(convID, []byte(thinkingBlock.Raw))
	log.Debugf("[CLAUDE-EXECUTOR] Cached thinking block for conversation %s (size=%d bytes)", convID, len(thinkingBlock.Raw))
}

// cacheThinkingFromResponseWithMessages extracts and caches thinking blocks using pre-extracted messages JSON.
// This is used when we need to cache with the original messages (before any injection modifications).
func (e *ClaudeExecutor) cacheThinkingFromResponseWithMessages(responseBody []byte, messagesJSON string) {
	if e.thinkingCache == nil {
		return
	}
	if messagesJSON == "" {
		return
	}

	// Extract thinking block from response content
	content := gjson.GetBytes(responseBody, "content")
	if !content.IsArray() {
		return
	}

	var thinkingBlock gjson.Result
	content.ForEach(func(_, block gjson.Result) bool {
		blockType := block.Get("type").String()
		if blockType == "thinking" || blockType == "redacted_thinking" {
			thinkingBlock = block
			return false // stop, found it
		}
		return true
	})

	if !thinkingBlock.Exists() {
		return // No thinking block in response
	}

	// At storage time, the assistant's index will be len(messages) - it's the next message after the request
	assistantIdx := int(gjson.Get(messagesJSON, "#").Int())
	convID := cache.GenerateStableConversationID([]byte(messagesJSON), assistantIdx)
	e.thinkingCache.Set(convID, []byte(thinkingBlock.Raw))
}

// cacheThinkingFromStreamAccum caches a pre-built thinking block from streaming accumulation.
// This is called after accumulating thinking_delta events in the streaming path.
func (e *ClaudeExecutor) cacheThinkingFromStreamAccum(requestPayload []byte, thinkingBlock []byte) {
	if e.thinkingCache == nil {
		return
	}

	// Generate conversation ID from request messages
	messages := gjson.GetBytes(requestPayload, "messages")
	if !messages.Exists() {
		return
	}

	// At storage time, the assistant's index will be len(messages) - it's the next message after the request
	assistantIdx := int(gjson.GetBytes(requestPayload, "messages.#").Int())
	convID := cache.GenerateStableConversationID([]byte(messages.Raw), assistantIdx)
	e.thinkingCache.Set(convID, thinkingBlock)
	log.Debugf("[CLAUDE-EXECUTOR-STREAM] Cached thinking block for conversation %s (size=%d bytes)", convID, len(thinkingBlock))
}

// cacheThinkingFromStreamAccumWithMessages caches a thinking block using pre-extracted messages JSON.
// This is used when we need to cache with the original messages (before any injection modifications).
func (e *ClaudeExecutor) cacheThinkingFromStreamAccumWithMessages(messagesJSON string, thinkingBlock []byte) {
	if e.thinkingCache == nil {
		return
	}
	if messagesJSON == "" {
		return
	}

	// At storage time, the assistant's index will be len(messages) - it's the next message after the request
	assistantIdx := int(gjson.Get(messagesJSON, "#").Int())
	convID := cache.GenerateStableConversationID([]byte(messagesJSON), assistantIdx)
	e.thinkingCache.Set(convID, thinkingBlock)
}
