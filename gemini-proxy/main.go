package main

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// ============================================================================
// Configuration
// ============================================================================

type Config struct {
	Port         string
	GeminiAPIKey string
	DelayBetween time.Duration
	BaseURL      string
}

var config = Config{
	Port:         "8080",
	GeminiAPIKey: "",
	DelayBetween: 4 * time.Second,
	BaseURL:      "https://generativelanguage.googleapis.com/v1beta/openai",
}

const tokenHeader = "X-Balloons-Proxy-Token"

var configMu sync.RWMutex
var managedToken string
var dashboardToken = rand.Text()
var managedKeys = make(map[string]string)
var managedKeyVersion int

var transport = http.DefaultTransport.(*http.Transport).Clone()
var httpClient = &http.Client{
	Timeout:   45 * time.Second,
	Transport: transport,
	CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
		return http.ErrUseLastResponse
	},
}

// ============================================================================
// Event Logger - SSE broadcast
// ============================================================================

type LogEntry struct {
	Tag       string `json:"tag"`
	Message   string `json:"message"`
	Stage     string `json:"stage"`
	Timestamp string `json:"timestamp"`
}

type EventBroadcaster struct {
	mu      sync.RWMutex
	clients map[chan LogEntry]bool
}

var broadcaster = &EventBroadcaster{clients: make(map[chan LogEntry]bool)}

func (b *EventBroadcaster) Subscribe() chan LogEntry {
	ch := make(chan LogEntry, 50)
	b.mu.Lock()
	b.clients[ch] = true
	b.mu.Unlock()
	return ch
}

func (b *EventBroadcaster) Unsubscribe(ch chan LogEntry) {
	b.mu.Lock()
	delete(b.clients, ch)
	b.mu.Unlock()
}

func (b *EventBroadcaster) Send(tag, msg, stage string) {
	entry := LogEntry{Tag: tag, Message: msg, Stage: stage, Timestamp: time.Now().Format(time.RFC3339)}
	b.mu.RLock()
	for ch := range b.clients {
		select {
		case ch <- entry:
		default:
		}
	}
	b.mu.RUnlock()
	log.Printf("[%s] %s", tag, msg)
}

// ============================================================================
// Request History
// ============================================================================

type RequestRecord struct {
	ID         int    `json:"id"`
	Model      string `json:"model"`
	Status     string `json:"status"` // queued, processing, ok, error
	StatusCode int    `json:"status_code"`
	Detail     string `json:"detail"`
	Duration   string `json:"duration"`
	ReceivedAt string `json:"received_at"`
}

type RequestHistory struct {
	mu      sync.RWMutex
	records []*RequestRecord
}

var history = &RequestHistory{}

func (h *RequestHistory) Add(r *RequestRecord) {
	h.mu.Lock()
	h.records = append(h.records, r)
	if len(h.records) > 100 {
		h.records = h.records[len(h.records)-100:]
	}
	h.mu.Unlock()
}

func (h *RequestHistory) Update(id int, status string, statusCode int, detail string, duration string) {
	h.mu.Lock()
	for i := len(h.records) - 1; i >= 0; i-- {
		if h.records[i].ID == id {
			h.records[i].Status = status
			h.records[i].StatusCode = statusCode
			h.records[i].Detail = detail
			h.records[i].Duration = duration
			break
		}
	}
	h.mu.Unlock()
}

func (h *RequestHistory) GetAll() []*RequestRecord {
	h.mu.RLock()
	defer h.mu.RUnlock()
	// Return reversed (newest first)
	out := make([]*RequestRecord, len(h.records))
	for i, r := range h.records {
		entry := *r
		out[len(h.records)-1-i] = &entry
	}
	return out
}

// ============================================================================
// Request Queue
// ============================================================================

type QueueResponse struct {
	StatusCode int
	Headers    http.Header
	Body       []byte
	Error      error
}

type RequestQueue struct {
	mu             sync.Mutex
	pending        chan struct{}
	forwardSlot    chan struct{}
	counter        int
	processed      int
	failed         int
	lastReq        time.Time
	currentRequest string
}

// ponytail: serialize upstream requests to preserve pacing. Several upstream
// slots would need a rate limiter to coordinate request starts.
var reqQueue = &RequestQueue{pending: make(chan struct{}, 8), forwardSlot: make(chan struct{}, 1)}

func (q *RequestQueue) process(r *http.Request, body []byte, model string) *QueueResponse {
	q.mu.Lock()
	q.counter++
	id := q.counter
	q.mu.Unlock()

	history.Add(&RequestRecord{ID: id, Model: model, Status: "queued", ReceivedAt: time.Now().Format(time.RFC3339)})
	broadcaster.Send("QUEUE", fmt.Sprintf("#%d enqueued | model=%s | active ~%d", id, model, len(q.pending)), "queue")
	ctx := r.Context()
	start := time.Now()
	select {
	case <-ctx.Done():
		history.Update(id, "cancelled", 0, "", time.Since(start).Round(time.Millisecond).String())
		return nil
	case q.forwardSlot <- struct{}{}:
		defer func() { <-q.forwardSlot }()
	}

	q.mu.Lock()
	q.currentRequest = fmt.Sprintf("#%d", id)
	q.mu.Unlock()
	defer func() {
		q.mu.Lock()
		q.currentRequest = ""
		q.mu.Unlock()
	}()

	configMu.RLock()
	wait := config.DelayBetween - time.Since(q.lastReq)
	configMu.RUnlock()
	if wait > 0 {
		broadcaster.Send("QUEUE", fmt.Sprintf("#%d waiting %.1fs (rate limit)", id, wait.Seconds()), "wait")
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
		case <-timer.C:
		}
		timer.Stop()
	}
	if ctx.Err() != nil {
		history.Update(id, "cancelled", 0, "", time.Since(start).Round(time.Millisecond).String())
		return nil
	}

	broadcaster.Send("PROXY", fmt.Sprintf("#%d forwarding to Gemini | model=%s", id, model), "proxy")
	history.Update(id, "processing", 0, "forwarding to Gemini...", "")
	q.lastReq = time.Now()
	resp := forwardRequest(r, body)
	dur := time.Since(start).Round(time.Millisecond).String()
	if ctx.Err() != nil {
		history.Update(id, "cancelled", 0, "", dur)
		return nil
	}

	tag, stage := "PROXY", "done"
	status, detail := "ok", fmt.Sprintf("%d bytes", len(resp.Body))
	q.mu.Lock()
	if resp.Error != nil || resp.StatusCode >= 400 {
		q.failed++
		tag, stage = "ERROR", "error"
		status, detail = "error", fmt.Sprintf("status=%d", resp.StatusCode)
	} else {
		q.processed++
	}
	q.mu.Unlock()
	history.Update(id, status, resp.StatusCode, detail, dur)
	broadcaster.Send(tag, fmt.Sprintf("#%d %s | %s | %s", id, status, detail, dur), stage)
	return resp
}

const maxBodySize = 8 << 20

func forwardRequest(r *http.Request, body []byte) *QueueResponse {
	targetURL := config.BaseURL + strings.TrimPrefix(r.URL.RequestURI(), "/v1")
	req, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, bytes.NewReader(body))
	if err != nil {
		return &QueueResponse{Error: err, StatusCode: http.StatusBadGateway}
	}
	req.Header.Set("Content-Type", "application/json")
	authorization := r.Header.Get("Authorization")
	configMu.RLock()
	if managedToken != "" && authorization != "Bearer gemini-proxy-key" {
		key := managedKeys[strings.TrimPrefix(authorization, "Bearer ")]
		authorization = "Bearer " + key
	} else if authorization == "" || authorization == "Bearer gemini-proxy-key" || config.GeminiAPIKey != "" {
		authorization = "Bearer " + config.GeminiAPIKey
	}
	configMu.RUnlock()
	if authorization == "" || authorization == "Bearer " {
		return &QueueResponse{
			StatusCode: http.StatusUnauthorized,
			Headers:    http.Header{"Content-Type": {"application/json"}},
			Body:       []byte(`{"error":{"message":"Gemini API key is missing"}}`),
		}
	}
	req.Header.Set("Authorization", authorization)

	resp, err := httpClient.Do(req)
	if err != nil {
		return &QueueResponse{Error: err, StatusCode: http.StatusBadGateway}
	}
	defer resp.Body.Close()
	responseBody, err := io.ReadAll(io.LimitReader(resp.Body, maxBodySize+1))
	if err != nil {
		return &QueueResponse{Error: err, StatusCode: http.StatusBadGateway}
	}
	if len(responseBody) > maxBodySize {
		return &QueueResponse{Error: errors.New("Gemini response is too large"), StatusCode: http.StatusBadGateway}
	}
	return &QueueResponse{StatusCode: resp.StatusCode, Headers: resp.Header, Body: responseBody}
}

// ============================================================================
// Sanitize unsupported OpenAI fields
// ============================================================================

var unsupportedFields = []string{
	"frequency_penalty", "presence_penalty", "logprobs", "top_logprobs",
	"logit_bias", "user", "seed", "service_tier", "store", "suffix", "best_of",
}

func sanitizeRequestBody(body []byte) ([]byte, string) {
	var data map[string]interface{}
	if err := json.Unmarshal(body, &data); err != nil {
		return body, ""
	}
	removed := []string{}
	for _, f := range unsupportedFields {
		if _, ok := data[f]; ok {
			delete(data, f)
			removed = append(removed, f)
		}
	}
	model, _ := data["model"].(string)
	if len(removed) > 0 {
		broadcaster.Send("SANITIZE", fmt.Sprintf("Stripped: %s", strings.Join(removed, ", ")), "sanitize")
		b, _ := json.Marshal(data)
		return b, model
	}
	return body, model
}

// ============================================================================
// HTTP Handlers
// ============================================================================

func proxyHandler(w http.ResponseWriter, r *http.Request) {
	select {
	case reqQueue.pending <- struct{}{}:
		defer func() { <-reqQueue.pending }()
	default:
		w.Header().Set("Retry-After", "1")
		http.Error(w, "Gemini proxy queue is full", http.StatusServiceUnavailable)
		return
	}
	defer r.Body.Close()
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodySize))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			http.Error(w, "Request body is too large", http.StatusRequestEntityTooLarge)
		} else {
			http.Error(w, "Failed to read body", http.StatusBadRequest)
		}
		return
	}

	broadcaster.Send("RECV", fmt.Sprintf("%s %s | %d bytes", r.Method, r.URL.Path, len(body)), "recv")
	body, model := sanitizeRequestBody(body)
	resp := reqQueue.process(r, body, model)
	if resp == nil {
		return
	}
	if resp.Error != nil {
		http.Error(w, "Gemini upstream request failed", resp.StatusCode)
		return
	}
	for _, header := range []string{"Content-Type", "Content-Encoding", "Retry-After", "X-Request-Id"} {
		if value := resp.Headers.Get(header); value != "" {
			w.Header().Set(header, value)
		}
	}
	w.WriteHeader(resp.StatusCode)
	w.Write(resp.Body)
}

func modelsHandler(w http.ResponseWriter, r *http.Request) {
	models := []map[string]string{}
	for _, model := range []string{"gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"} {
		models = append(models, map[string]string{"id": model, "object": "model", "owned_by": "google"})
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{"object": "list", "data": models})
}

func statusHandler(w http.ResponseWriter, r *http.Request) {
	configMu.RLock()
	delay, keySet := config.DelayBetween.Seconds(), config.GeminiAPIKey != "" || len(managedKeys) > 0
	keyVersion := managedKeyVersion
	configMu.RUnlock()
	reqQueue.mu.Lock()
	s := map[string]interface{}{
		"status":          "running",
		"queue_pending":   max(0, len(reqQueue.pending)-len(reqQueue.forwardSlot)),
		"total_received":  reqQueue.counter,
		"processed":       reqQueue.processed,
		"failed":          reqQueue.failed,
		"delay_seconds":   delay,
		"api_key_set":     keySet,
		"current_request": reqQueue.currentRequest,
	}
	reqQueue.mu.Unlock()
	if managedToken != "" {
		s["instance"] = fmt.Sprintf("%x", sha256.Sum256([]byte(managedToken)))
		s["key_version"] = keyVersion
	}
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(s)
}

func historyHandler(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(history.GetAll())
}

func matchesToken(got, want string) bool {
	return want != "" && subtle.ConstantTimeCompare([]byte(got), []byte(want)) == 1
}

func configHandler(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method == "POST" {
		token := r.Header.Get(tokenHeader)
		if !matchesToken(token, managedToken) && !matchesToken(token, dashboardToken) {
			http.Error(w, "Proxy authorization required", http.StatusUnauthorized)
			return
		}
		var update struct {
			DelaySeconds *float64 `json:"delay_seconds"`
			APIKey       string   `json:"api_key"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&update); err != nil {
			http.Error(w, "Invalid proxy configuration", http.StatusBadRequest)
			return
		}
		if update.DelaySeconds != nil && (*update.DelaySeconds < 0 || *update.DelaySeconds > 60) {
			http.Error(w, "Delay must be between 0 and 60 seconds", http.StatusBadRequest)
			return
		}
		configMu.Lock()
		if update.DelaySeconds != nil {
			config.DelayBetween = time.Duration(*update.DelaySeconds * float64(time.Second))
		}
		if update.APIKey != "" {
			config.GeminiAPIKey = update.APIKey
		}
		configMu.Unlock()
		json.NewEncoder(w).Encode(map[string]string{"status": "updated"})
		return
	}
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	configMu.RLock()
	delay, keySet := config.DelayBetween.Seconds(), config.GeminiAPIKey != ""
	configMu.RUnlock()
	json.NewEncoder(w).Encode(map[string]interface{}{"delay_seconds": delay, "api_key_set": keySet})
}

// SSE endpoint for real-time logs
func logsStreamHandler(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch := broadcaster.Subscribe()
	defer broadcaster.Unsubscribe(ch)
	flusher.Flush()

	ctx := r.Context()
	for {
		select {
		case <-ctx.Done():
			return
		case entry := <-ch:
			data, _ := json.Marshal(entry)
			fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}
}

func localOnly(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Host != net.JoinHostPort("127.0.0.1", config.Port) && r.Host != net.JoinHostPort("localhost", config.Port) {
			http.Error(w, "Loopback host required", http.StatusForbidden)
			return
		}
		if origin := r.Header.Get("Origin"); origin != "" && origin != "http://"+r.Host {
			http.Error(w, "Cross-origin access is disabled", http.StatusForbidden)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/v1/") && managedToken != "" && !matchesToken(r.Header.Get(tokenHeader), managedToken) {
			http.Error(w, "Proxy authorization required", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func dashboardHandler(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	data, err := os.ReadFile("dashboard.html")
	if err != nil {
		http.Error(w, "Dashboard file not found", http.StatusInternalServerError)
		return
	}
	html := strings.NewReplacer("{{PORT}}", config.Port, "{{DASHBOARD_TOKEN}}", dashboardToken).Replace(string(data))
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Frame-Options", "DENY")
	w.Write([]byte(html))
}

func main() {
	transport.Proxy = nil
	managedToken = os.Getenv("BALLOONS_GEMINI_PROXY_TOKEN")
	config.GeminiAPIKey = os.Getenv("GEMINI_API_KEY")
	if len(os.Args) > 1 {
		config.GeminiAPIKey = os.Args[1]
	}
	if len(os.Args) > 2 {
		config.Port = os.Args[2]
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/api/status", statusHandler)
	mux.HandleFunc("/api/config", configHandler)
	mux.HandleFunc("/api/history", historyHandler)
	mux.HandleFunc("/api/logs/stream", logsStreamHandler)
	mux.HandleFunc("/v1/models", modelsHandler)
	mux.HandleFunc("/v1/", proxyHandler)
	mux.HandleFunc("/", dashboardHandler)

	server := &http.Server{
		Handler:           localOnly(mux),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		IdleTimeout:       90 * time.Second,
	}
	listener, err := net.Listen("tcp4", net.JoinHostPort("127.0.0.1", config.Port))
	if err != nil {
		log.Fatalf("Server failed: %v", err)
	}
	config.Port = fmt.Sprint(listener.Addr().(*net.TCPAddr).Port)
	if managedToken != "" {
		config.DelayBetween = 200 * time.Millisecond
		go func() {
			scanner := bufio.NewScanner(os.Stdin)
			for scanner.Scan() {
				var credential struct{ Alias, Key string }
				if json.Unmarshal(scanner.Bytes(), &credential) != nil || credential.Alias == "" || credential.Key == "" {
					continue
				}
				configMu.Lock()
				if credential.Alias == "gemini-proxy-key" {
					config.GeminiAPIKey = credential.Key
				} else {
					managedKeys[credential.Alias] = credential.Key
				}
				managedKeyVersion++
				configMu.Unlock()
			}
			server.Close()
			listener.Close()
		}()
	}
	log.Printf("Gemini proxy ready at http://%s", listener.Addr())
	if err := server.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("Server failed: %v", err)
	}
}
