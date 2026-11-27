package llm

import (
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/openai/openai-go/v3/option"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/helixdb/helix-foundry/backend/ai"
	"github.com/helixdb/helix-foundry/backend/ontologyagent"
)

// redirectTo stands in for api.aimlapi.com, answering its every request
// with a redirect to target, and sends a request for any other host on.
type redirectTo struct {
	target string
	hits   atomic.Int32
}

func (h *redirectTo) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Host != "api.aimlapi.com" {
		return http.DefaultTransport.RoundTrip(r)
	}
	h.hits.Add(1)
	return &http.Response{StatusCode: http.StatusTemporaryRedirect, Request: r, Body: http.NoBody,
		Header: http.Header{"Location": {h.target}}}, nil
}

// An AI/ML API setting's calls go to https://api.aimlapi.com/v1 with its key,
// and a redirect from there to another host is not followed, so the key
// never reaches it.
func TestNewSendsAIMLAPIKeyToItsHostAlone(t *testing.T) {
	catalog, err := ai.VendoredCatalog()
	require.NoError(t, err)
	var elsewhere atomic.Int32
	var leaked atomic.Bool
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		elsewhere.Add(1)
		leaked.Store(r.Header.Get("Authorization") != "")
		writeChunks(w, chunk(`{"content":"hi"}`, "stop"))
	}))
	defer other.Close()
	model := ai.Model{Name: "openai/gpt-5-mini", Price: ai.PriceRates{Input: 250, Output: 2000}}
	b, err := New(ai.Resolved{Settings: ai.Settings{Provider: ai.AIMLAPI{}, Models: ai.Roles{Draft: model, Ask: model, Extract: model, Verify: model}},
		Key: ontologyagent.NewModelKey("aiml-test-key")}, catalog)
	require.NoError(t, err)
	chat := b.Model.(*chatModel)
	assert.Nil(t, chat.calls, "a cloud API, bounded by no gate")

	var sent *http.Request
	hop := &redirectTo{target: other.URL + "/v1/chat/completions"}
	// The guarded client's redirect rule over a transport that answers in
	// place of the network, with what was sent recorded on the way out.
	chat.service.Options = append(chat.service.Options,
		option.WithHTTPClient(&http.Client{Transport: hop, CheckRedirect: guarded(ai.Rules{}).CheckRedirect}),
		option.WithMaxRetries(0),
		option.WithMiddleware(func(r *http.Request, next option.MiddlewareNext) (*http.Response, error) {
			sent = r.Clone(r.Context())
			return next(r)
		}))
	_, err = collect(t, chat, Request{MaxOutput: 100})
	require.Error(t, err, "a redirect is an error, never followed")
	require.NotNil(t, sent)
	assert.Equal(t, "https://api.aimlapi.com/v1/chat/completions", sent.URL.String())
	assert.Equal(t, "Bearer aiml-test-key", sent.Header.Get("Authorization"))
	assert.Positive(t, hop.hits.Load())
	assert.Zero(t, elsewhere.Load(), "the other host was never called")
	assert.False(t, leaked.Load(), "the key never reached the other host")
}
