//                           _       _
// __      _____  __ ___   ___  __ _| |_ ___
// \ \ /\ / / _ \/ _` \ \ / / |/ _` | __/ _ \
//  \ V  V /  __/ (_| |\ V /| | (_| | ||  __/
//   \_/\_/ \___|\__,_| \_/ |_|\__,_|\__\___|
//
//  Copyright © 2016 - 2026 Weaviate B.V. All rights reserved.
//
//  CONTACT: hello@weaviate.io
//

package voyageai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/weaviate/weaviate/usecases/modulecomponents"

	"github.com/pkg/errors"
	"github.com/sirupsen/logrus"
	"github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestClient(t *testing.T) {
	t.Run("when all is fine", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{t: t})
		defer server.Close()
		c := &Client{
			apiKey:     "apiKey",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}
		expected := &modulecomponents.VectorizationResult[[]float32]{
			Text:       []string{"This is my text"},
			Vector:     [][]float32{{0.1, 0.2, 0.3}},
			Dimensions: 3,
		}
		res, _, _, err := c.Vectorize(context.Background(), []string{"This is my text"}, Settings{Model: "voyage-2", BaseURL: server.URL})

		assert.Nil(t, err)
		assert.Equal(t, expected, res)
	})

	t.Run("when the context is expired", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{t: t})
		defer server.Close()
		c := &Client{
			apiKey:     "apiKey",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}
		ctx, cancel := context.WithDeadline(context.Background(), time.Now())
		defer cancel()

		_, _, _, err := c.Vectorize(ctx, []string{"This is my text"}, Settings{Model: "voyage-2"})

		require.NotNil(t, err)
		assert.Contains(t, err.Error(), "context deadline exceeded")
	})

	t.Run("when the server returns an error", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{
			t:           t,
			serverError: errors.Errorf("nope, not gonna happen"),
		})
		defer server.Close()
		c := &Client{
			apiKey:     "apiKey",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}
		_, _, _, err := c.Vectorize(context.Background(), []string{"This is my text"}, Settings{Model: "voyage-2", BaseURL: server.URL})

		require.NotNil(t, err)
		assert.Equal(t, err.Error(), "connection to VoyageAI failed with status: 500 error: nope, not gonna happen")
	})

	t.Run("when VoyageAI key is passed using VoyageAIre-Api-Key header", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{t: t})
		defer server.Close()
		c := &Client{
			apiKey:     "",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}
		ctxWithValue := context.WithValue(context.Background(),
			"X-Voyageai-Api-Key", []string{"some-key"})

		expected := &modulecomponents.VectorizationResult[[]float32]{
			Text:       []string{"This is my text"},
			Vector:     [][]float32{{0.1, 0.2, 0.3}},
			Dimensions: 3,
		}
		res, _, _, err := c.Vectorize(ctxWithValue, []string{"This is my text"}, Settings{Model: "voyage-2", BaseURL: server.URL})

		require.Nil(t, err)
		assert.Equal(t, expected, res)
	})

	t.Run("when VoyageAI key is empty", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{t: t})
		defer server.Close()
		c := &Client{
			apiKey:     "",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}
		ctx, cancel := context.WithDeadline(context.Background(), time.Now())
		defer cancel()

		_, _, _, err := c.Vectorize(ctx, []string{"This is my text"}, Settings{Model: "voyage-2"})

		require.NotNil(t, err)
		assert.Equal(t, err.Error(), "VoyageAI API Key: no api key found "+
			"neither in request header: X-VoyageAI-Api-Key "+
			"nor in environment variable under VOYAGEAI_APIKEY")
	})

	t.Run("when X-VoyageAI-Api-Key header is passed but empty", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{t: t})
		defer server.Close()
		c := &Client{
			apiKey:     "",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}
		ctxWithValue := context.WithValue(context.Background(),
			"X-VoyageAI-Api-Key", []string{""})

		_, _, _, err := c.Vectorize(ctxWithValue, []string{"This is my text"}, Settings{Model: "voyage-2"})

		require.NotNil(t, err)
		assert.Equal(t, err.Error(), "VoyageAI API Key: no api key found "+
			"neither in request header: X-VoyageAI-Api-Key "+
			"nor in environment variable under VOYAGEAI_APIKEY")
	})

	t.Run("when X-VoyageAI-BaseURL header is passed", func(t *testing.T) {
		server := httptest.NewServer(&fakeHandler{t: t})
		defer server.Close()
		c := &Client{
			apiKey:     "",
			httpClient: &http.Client{},
			urlBuilder: &fakeVoyageaiUrlBuilder{
				origin:   server.URL,
				pathMask: "/embeddings",
			},
			logger: nullLogger(),
		}

		baseURL := "http://default-url.com"
		ctxWithValue := context.WithValue(context.Background(),
			"X-Voyageai-Baseurl", []string{"http://base-url-passed-in-header.com"})

		buildURL, err := c.getVoyageAIUrl(ctxWithValue, baseURL, "test-model", "pa-key")
		assert.NoError(t, err)
		assert.Equal(t, "http://base-url-passed-in-header.com/embeddings", buildURL)

		buildURL, err = c.getVoyageAIUrl(context.TODO(), baseURL, "test-model", "pa-key")
		assert.NoError(t, err)
		assert.Equal(t, "http://default-url.com/embeddings", buildURL)
	})
}

type fakeHandler struct {
	t           *testing.T
	serverError error
}

func (f *fakeHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	assert.Equal(f.t, http.MethodPost, r.Method)

	if f.serverError != nil {
		resp := embeddingsResponse{
			Detail: "nope, not gonna happen",
		}
		outBytes, err := json.Marshal(resp)
		require.Nil(f.t, err)

		w.WriteHeader(http.StatusInternalServerError)
		w.Write(outBytes)
		return
	}

	bodyBytes, err := io.ReadAll(r.Body)
	require.Nil(f.t, err)
	defer r.Body.Close()

	var req embeddingsRequest
	require.Nil(f.t, json.Unmarshal(bodyBytes, &req))

	assert.NotNil(f.t, req)
	assert.NotEmpty(f.t, req.Input)

	resp := embeddingsResponse{
		Data: []embeddingsDataResponse{{Embedding: []float32{0.1, 0.2, 0.3}}},
	}
	outBytes, err := json.Marshal(resp)
	require.Nil(f.t, err)

	w.Write(outBytes)
}

func nullLogger() logrus.FieldLogger {
	l, _ := test.NewNullLogger()
	return l
}

type fakeVoyageaiUrlBuilder struct {
	origin   string
	pathMask string
}

func (c *fakeVoyageaiUrlBuilder) URL(baseURL, model string) string {
	if baseURL != "" {
		return fmt.Sprintf("%s%s", baseURL, c.pathMask)
	}
	return fmt.Sprintf("%s%s", c.origin, c.pathMask)
}

func TestResolveBaseURL(t *testing.T) {
	tests := []struct {
		name       string
		configured string
		apiKey     string
		want       string
	}{
		{"regular key, nothing configured", "", "pa-123", DefaultBaseURL},
		{"atlas key, nothing configured", "", "al-123", MongoDBBaseURL},
		{"atlas key, persisted class default", DefaultBaseURL, "al-123", MongoDBBaseURL},
		{"regular key, persisted class default", DefaultBaseURL, "pa-123", DefaultBaseURL},
		{"atlas key, custom base URL wins", "https://proxy.example.com/v1", "al-123", "https://proxy.example.com/v1"},
		{"regular key, custom base URL wins", "https://proxy.example.com/v1", "pa-123", "https://proxy.example.com/v1"},
		{"no key", "", "", DefaultBaseURL},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, ResolveBaseURL(tt.configured, tt.apiKey))
		})
	}
}

func TestGetVoyageAIUrlKeyBasedHost(t *testing.T) {
	c := &Client{urlBuilder: &fakeVoyageaiUrlBuilder{pathMask: "/embeddings"}, logger: nullLogger()}
	header := context.WithValue(context.Background(), "X-Voyageai-Baseurl", []string{"https://header.example.com/v1"})

	u, err := c.getVoyageAIUrl(context.Background(), DefaultBaseURL, "voyage-4", "al-key")
	require.NoError(t, err)
	assert.Equal(t, "https://ai.mongodb.com/v1/embeddings", u)

	u, err = c.getVoyageAIUrl(context.Background(), DefaultBaseURL, "voyage-4", "pa-key")
	require.NoError(t, err)
	assert.Equal(t, "https://api.voyageai.com/v1/embeddings", u)

	u, err = c.getVoyageAIUrl(header, DefaultBaseURL, "voyage-4", "al-key")
	require.NoError(t, err)
	assert.Equal(t, "https://header.example.com/v1/embeddings", u)
}

// capturingServer records the last request and answers with the given body.
type capturingServer struct {
	header http.Header
	body   map[string]any
	status int
	reply  string
}

func (s *capturingServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.header = r.Header.Clone()
	b, _ := io.ReadAll(r.Body)
	s.body = map[string]any{}
	_ = json.Unmarshal(b, &s.body)
	if s.status != 0 {
		w.WriteHeader(s.status)
	}
	_, _ = w.Write([]byte(s.reply))
}

func newTestClient(serverURL, pathMask string) *Client {
	return &Client{
		apiKey:     "pa-key",
		httpClient: &http.Client{},
		urlBuilder: &fakeVoyageaiUrlBuilder{origin: serverURL, pathMask: pathMask},
		logger:     nullLogger(),
	}
}

func TestRequestHeaders(t *testing.T) {
	srv := &capturingServer{reply: `{"data":[{"embedding":[0.1,0.2]}]}`}
	server := httptest.NewServer(srv)
	defer server.Close()
	c := newTestClient(server.URL, "/embeddings")

	_, _, _, err := c.Vectorize(context.Background(), []string{"text"}, Settings{Model: "voyage-4", BaseURL: server.URL})
	require.NoError(t, err)

	assert.Equal(t, "voyage-4", srv.header.Get("X-Voyage-Model"))
	assert.Equal(t, srv.body["model"], srv.header.Get("X-Voyage-Model"))
	assert.True(t, strings.HasPrefix(srv.header.Get("X-Voyage-Wrapper"), "weaviate/"))
	assert.NotContains(t, srv.header.Get("User-Agent"), "voyageai")
	assert.Equal(t, "Bearer pa-key", srv.header.Get("Authorization"))
}

func TestSetRequestHeadersRequiresModel(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://example.com", nil)
	require.NoError(t, err)
	assert.Error(t, SetRequestHeaders(req, ""))
}

func TestContextualizedEmbeddings(t *testing.T) {
	oneChunk := `{"data":[{"index":0,"data":[{"embedding":[0.1,0.2],"index":0,"text":"a"}]},{"index":1,"data":[{"embedding":[0.3,0.4],"index":0,"text":"b"}]}]}`

	t.Run("documents are sent flat with auto-chunking", func(t *testing.T) {
		srv := &capturingServer{reply: oneChunk}
		server := httptest.NewServer(srv)
		defer server.Close()
		c := newTestClient(server.URL, "/contextualizedembeddings")

		res, _, _, err := c.Vectorize(context.Background(), []string{"a", "b"}, Settings{Model: "voyage-context-4", BaseURL: server.URL})
		require.NoError(t, err)
		assert.Equal(t, [][]float32{{0.1, 0.2}, {0.3, 0.4}}, res.Vector)

		assert.Equal(t, []any{"a", "b"}, srv.body["inputs"])
		assert.Equal(t, "document", srv.body["input_type"])
		assert.Equal(t, true, srv.body["enable_auto_chunking"])
		assert.EqualValues(t, 32000, srv.body["chunk_size"])
		assert.Equal(t, "voyage-context-4", srv.header.Get("X-Voyage-Model"))
	})

	t.Run("queries are nested without auto-chunking", func(t *testing.T) {
		srv := &capturingServer{reply: `{"data":[{"index":0,"data":[{"embedding":[0.1,0.2]}]}]}`}
		server := httptest.NewServer(srv)
		defer server.Close()
		c := newTestClient(server.URL, "/contextualizedembeddings")

		_, err := c.VectorizeQuery(context.Background(), []string{"q"}, Settings{Model: "voyage-context-4", BaseURL: server.URL})
		require.NoError(t, err)

		assert.Equal(t, []any{[]any{"q"}}, srv.body["inputs"])
		assert.Equal(t, "query", srv.body["input_type"])
		assert.NotContains(t, srv.body, "enable_auto_chunking")
		assert.NotContains(t, srv.body, "chunk_size")
	})

	t.Run("a document split into several chunks is an explicit error", func(t *testing.T) {
		reply := `{"data":[{"index":0,"data":[{"embedding":[0.1,0.2]},{"embedding":[0.3,0.4]}]}]}`
		server := httptest.NewServer(&capturingServer{reply: reply})
		defer server.Close()
		c := newTestClient(server.URL, "/contextualizedembeddings")

		_, _, _, err := c.Vectorize(context.Background(), []string{"very long"}, Settings{Model: "voyage-context-4", BaseURL: server.URL})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "split into 2 chunks")
	})

	t.Run("a document without embedding is an explicit error", func(t *testing.T) {
		server := httptest.NewServer(&capturingServer{reply: `{"data":[{"index":0,"data":[]}]}`})
		defer server.Close()
		c := newTestClient(server.URL, "/contextualizedembeddings")

		_, _, _, err := c.Vectorize(context.Background(), []string{"a"}, Settings{Model: "voyage-context-4", BaseURL: server.URL})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no embedding returned for input 0")
	})

	t.Run("API error detail is surfaced", func(t *testing.T) {
		server := httptest.NewServer(&capturingServer{status: 400, reply: `{"detail":"auto-chunking expects one string per document"}`})
		defer server.Close()
		c := newTestClient(server.URL, "/contextualizedembeddings")

		_, _, _, err := c.Vectorize(context.Background(), []string{"a"}, Settings{Model: "voyage-context-4", BaseURL: server.URL})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "auto-chunking expects one string per document")
	})
}

func TestEmbeddingCountMismatch(t *testing.T) {
	server := httptest.NewServer(&capturingServer{reply: `{"data":[{"embedding":[0.1]}]}`})
	defer server.Close()
	c := newTestClient(server.URL, "/embeddings")

	_, _, _, err := c.Vectorize(context.Background(), []string{"a", "b"}, Settings{Model: "voyage-4", BaseURL: server.URL})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "1 embeddings for 2 inputs")
}
