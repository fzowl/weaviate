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
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/weaviate/weaviate/entities/moduletools"

	"github.com/weaviate/weaviate/usecases/build"
	"github.com/weaviate/weaviate/usecases/modulecomponents"

	"github.com/pkg/errors"
	"github.com/sirupsen/logrus"
)

const (
	// DefaultBaseURL is the API host for regular Voyage AI keys.
	DefaultBaseURL = "https://api.voyageai.com/v1"
	// MongoDBBaseURL is the API host for keys issued by MongoDB Atlas ("al-" prefix).
	MongoDBBaseURL = "https://ai.mongodb.com/v1"

	mongoDBKeyPrefix = "al-"

	// contextualChunkSize is the chunk size (in tokens) used for auto-chunking
	// of contextualized embeddings, the largest the API accepts.
	contextualChunkSize = 32_000

	headerModel   = "X-Voyage-Model"
	headerWrapper = "X-Voyage-Wrapper"
)

// DefaultBaseURLForKey returns the API host to use when the user did not
// configure a base URL: "al-" keys are served by ai.mongodb.com, all others by
// api.voyageai.com (same rule as voyageai-python get_default_base_url()).
func DefaultBaseURLForKey(apiKey string) string {
	if strings.HasPrefix(apiKey, mongoDBKeyPrefix) {
		return MongoDBBaseURL
	}
	return DefaultBaseURL
}

// ResolveBaseURL returns the configured base URL, or the key-based default
// when it is empty or equal to DefaultBaseURL. Weaviate persists DefaultBaseURL
// into the class config of every new collection, so a stored DefaultBaseURL
// cannot be told apart from "not configured".
func ResolveBaseURL(configured, apiKey string) string {
	if configured == "" || configured == DefaultBaseURL {
		return DefaultBaseURLForKey(apiKey)
	}
	return configured
}

// SetRequestHeaders sets the headers Voyage AI expects on every request:
// the model being called and the integration (wrapper) making the call.
// The User-Agent is left to the HTTP client.
func SetRequestHeaders(req *http.Request, model string) error {
	if model == "" {
		return errors.New("VoyageAI model must not be empty")
	}
	version := build.Version
	if version == "" {
		version = "unknown"
	}
	req.Header.Set(headerModel, model)
	req.Header.Set(headerWrapper, "weaviate/"+version)
	return nil
}

type multimodalType string

const (
	text        multimodalType = "text"
	imageBase64 multimodalType = "image_base64"
	videoBase64 multimodalType = "video_base64"
)

type multimodalInput struct {
	Content []multimodalContent `json:"content,omitempty"`
}

type multimodalContent struct {
	MultimodalType multimodalType `json:"type,omitempty"`
	Text           string         `json:"text,omitempty"`
	ImageBase64    string         `json:"image_base64,omitempty"`
	VideoBase64    string         `json:"video_base64,omitempty"`
}

type embeddingsRequest struct {
	Input           []string          `json:"input,omitempty"`
	Inputs          []multimodalInput `json:"inputs,omitempty"`
	Model           string            `json:"model"`
	Truncation      bool              `json:"truncation,omitempty"`
	InputType       InputType         `json:"input_type,omitempty"`
	OutputDimension *int64            `json:"output_dimension,omitempty"`
}

// contextualDocumentsRequest embeds whole documents with auto-chunking.
// The API requires one string per document and input_type "document" in this mode.
type contextualDocumentsRequest struct {
	Inputs             []string  `json:"inputs"`
	InputType          InputType `json:"input_type"`
	Model              string    `json:"model"`
	OutputDimension    *int64    `json:"output_dimension,omitempty"`
	EnableAutoChunking bool      `json:"enable_auto_chunking"`
	ChunkSize          int       `json:"chunk_size"`
}

// contextualQueryRequest embeds queries; auto-chunking is not available for
// queries, each inner list holds exactly one query.
type contextualQueryRequest struct {
	Inputs          [][]string `json:"inputs"`
	InputType       InputType  `json:"input_type"`
	Model           string     `json:"model"`
	OutputDimension *int64     `json:"output_dimension,omitempty"`
}

type embeddingsDataResponse struct {
	Embedding []float32 `json:"embedding"`
}

type embeddingsResponse struct {
	Data   []embeddingsDataResponse `json:"data,omitempty"`
	Model  string                   `json:"model,omitempty"`
	Detail string                   `json:"detail,omitempty"`
	Usage  *modulecomponents.Usage  `json:"usage,omitempty"`
}

type contextualEmbeddingsDataResponse struct {
	Object    string    `json:"object"`
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index,omitempty"`
}

type contextualEmbeddingsInnerResponse struct {
	Object string                             `json:"object"`
	Data   []contextualEmbeddingsDataResponse `json:"data"`
	Index  int                                `json:"index,omitempty"`
}

type contextualEmbeddingsResponse struct {
	Object string                              `json:"object"`
	Data   []contextualEmbeddingsInnerResponse `json:"data"`
	Model  string                              `json:"model,omitempty"`
	Detail string                              `json:"detail,omitempty"`
	Usage  *modulecomponents.Usage             `json:"usage,omitempty"`
}

type UrlBuilder interface {
	URL(baseURL, model string) string
}

// IsContextualModel checks if the model is a contextual model
func IsContextualModel(model string) bool {
	// Contextual models have "context" in their name (e.g., voyage-context-3)
	return strings.Contains(model, "context")
}

type Client struct {
	apiKey     string
	httpClient *http.Client
	urlBuilder UrlBuilder
	logger     logrus.FieldLogger
}

type InputType string

const (
	Document InputType = "document"
	Query    InputType = "query"
)

type Settings struct {
	BaseURL    string
	Model      string
	Truncate   bool
	InputType  InputType
	Dimensions *int64
}

type VoyageRLModel struct {
	TokenLimit   int
	RequestLimit int
}

func New(apiKey string, timeout time.Duration, urlBuilder UrlBuilder, logger logrus.FieldLogger) *Client {
	return &Client{
		apiKey:     apiKey,
		httpClient: modulecomponents.NewBaseHttpClient(timeout),
		urlBuilder: urlBuilder,
		logger:     logger,
	}
}

func (c *Client) Vectorize(ctx context.Context, input []string, settings Settings,
) (*modulecomponents.VectorizationResult[[]float32], *modulecomponents.RateLimits, int, error) {
	var resBody *embeddingsResponse
	var err error

	if IsContextualModel(settings.Model) {
		// Contextualized API: one string per document, auto-chunked by the API
		resBody, err = c.vectorize(ctx, settings.BaseURL, settings.Model, contextualDocumentsRequest{
			Inputs:             input,
			InputType:          Document,
			Model:              settings.Model,
			OutputDimension:    settings.Dimensions,
			EnableAutoChunking: true,
			ChunkSize:          contextualChunkSize,
		})
	} else {
		// Use regular embeddings API format
		resBody, err = c.vectorize(ctx, settings.BaseURL, settings.Model, embeddingsRequest{
			Input:           input,
			Model:           settings.Model,
			Truncation:      settings.Truncate,
			InputType:       Document,
			OutputDimension: settings.Dimensions,
		})
	}

	if err != nil {
		return nil, nil, 0, err
	}
	res, usage, err := c.getVectorizationResult(input, resBody)
	return res, nil, usage, err
}

func (c *Client) VectorizeQuery(ctx context.Context, input []string, settings Settings,
) (*modulecomponents.VectorizationResult[[]float32], error) {
	var resBody *embeddingsResponse
	var err error

	if IsContextualModel(settings.Model) {
		// Contextualized API, query mode: no auto-chunking, one query per inner list
		inputs2D := make([][]string, len(input))
		for i, v := range input {
			inputs2D[i] = []string{v}
		}
		resBody, err = c.vectorize(ctx, settings.BaseURL, settings.Model, contextualQueryRequest{
			Inputs:          inputs2D,
			InputType:       Query,
			Model:           settings.Model,
			OutputDimension: settings.Dimensions,
		})
	} else {
		// Use regular embeddings API format
		resBody, err = c.vectorize(ctx, settings.BaseURL, settings.Model, embeddingsRequest{
			Input:           input,
			Model:           settings.Model,
			Truncation:      settings.Truncate,
			InputType:       Query,
			OutputDimension: settings.Dimensions,
		})
	}

	if err != nil {
		return nil, err
	}
	res, _, err := c.getVectorizationResult(input, resBody)
	return res, err
}

func (c *Client) VectorizeMultiModal(ctx context.Context, texts, images, videos []string,
	settings Settings,
) (*modulecomponents.VectorizationCLIPResult[[]float32], error) {
	request := c.getMultiModalEmbeddingsRequest(texts, images, videos, settings)
	resBody, err := c.vectorize(ctx, settings.BaseURL, settings.Model, request)
	if err != nil {
		return nil, err
	}

	var textVectors, imageVectors, videoVectors [][]float32
	textEnd := len(texts)
	imageEnd := textEnd + len(images)
	for i := range resBody.Data {
		if i < textEnd {
			textVectors = append(textVectors, resBody.Data[i].Embedding)
		} else if i < imageEnd {
			imageVectors = append(imageVectors, resBody.Data[i].Embedding)
		} else {
			videoVectors = append(videoVectors, resBody.Data[i].Embedding)
		}
	}

	res := &modulecomponents.VectorizationCLIPResult[[]float32]{
		TextVectors:  textVectors,
		ImageVectors: imageVectors,
		VideoVectors: videoVectors,
	}
	return res, nil
}

func (c *Client) getMultiModalEmbeddingsRequest(texts, images, videos []string, settings Settings,
) embeddingsRequest {
	inputs := make([]multimodalInput, len(texts)+len(images)+len(videos))
	for i := range texts {
		inputs[i] = multimodalInput{Content: []multimodalContent{{Text: texts[i], MultimodalType: text}}}
	}
	offset := len(texts)
	for i := range images {
		if !strings.HasPrefix(images[i], "data:") {
			inputs[offset+i] = multimodalInput{Content: []multimodalContent{{ImageBase64: fmt.Sprintf("data:image/png;base64,%s", images[i]), MultimodalType: imageBase64}}}
		} else {
			inputs[offset+i] = multimodalInput{Content: []multimodalContent{{ImageBase64: images[i], MultimodalType: imageBase64}}}
		}
	}
	offset = len(texts) + len(images)
	for i := range videos {
		if !strings.HasPrefix(videos[i], "data:") {
			inputs[offset+i] = multimodalInput{Content: []multimodalContent{{VideoBase64: fmt.Sprintf("data:video/mp4;base64,%s", videos[i]), MultimodalType: videoBase64}}}
		} else {
			inputs[offset+i] = multimodalInput{Content: []multimodalContent{{VideoBase64: videos[i], MultimodalType: videoBase64}}}
		}
	}
	return embeddingsRequest{
		Inputs:     inputs,
		Model:      settings.Model,
		Truncation: settings.Truncate,
		InputType:  settings.InputType,
	}
}

func (c *Client) vectorize(ctx context.Context, baseURL, model string, request interface{},
) (*embeddingsResponse, error) {
	// Marshal the request body
	body, err := json.Marshal(request)
	if err != nil {
		return nil, errors.Wrap(err, "marshal body")
	}

	apiKey, err := c.getApiKey(ctx)
	if err != nil {
		return nil, errors.Wrap(err, "VoyageAI API Key")
	}
	url, err := c.getVoyageAIUrl(ctx, baseURL, model, apiKey)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", url,
		bytes.NewReader(body))
	if err != nil {
		return nil, errors.Wrap(err, "create POST request")
	}

	req.Header.Add("Authorization", fmt.Sprintf("Bearer %s", apiKey))
	req.Header.Add("Content-Type", "application/json")
	if err := SetRequestHeaders(req, model); err != nil {
		return nil, err
	}

	res, err := c.httpClient.Do(req)
	if err != nil {
		return nil, errors.Wrap(err, "send POST request")
	}
	defer res.Body.Close()
	bodyBytes, err := io.ReadAll(res.Body)
	if err != nil {
		return nil, errors.Wrap(err, "read response body")
	}

	// Handle different response formats for contextual vs regular embeddings
	var resBody *embeddingsResponse

	if IsContextualModel(model) {
		// Parse contextual embeddings response (nested structure)
		var ctxResBody contextualEmbeddingsResponse
		if err := json.Unmarshal(bodyBytes, &ctxResBody); err != nil {
			return nil, errors.Wrapf(err, "unmarshal contextual response body. got: %v", string(bodyBytes))
		}

		if res.StatusCode != 200 {
			return nil, errors.New(c.getErrorMessage(res.StatusCode, ctxResBody.Detail))
		}

		// Convert nested structure to flat structure: Weaviate stores one
		// vector per input, so every document must come back as one chunk.
		flatData := make([]embeddingsDataResponse, len(ctxResBody.Data))
		for i, innerData := range ctxResBody.Data {
			switch len(innerData.Data) {
			case 1:
				flatData[i] = embeddingsDataResponse{
					Embedding: innerData.Data[0].Embedding,
				}
			case 0:
				return nil, errors.Errorf("VoyageAI contextualized embeddings: no embedding returned for input %d", i)
			default:
				return nil, errors.Errorf("VoyageAI contextualized embeddings: input %d exceeds the chunk size of %d tokens "+
					"and was split into %d chunks, but only one vector per object can be stored; shorten the input",
					i, contextualChunkSize, len(innerData.Data))
			}
		}
		resBody = &embeddingsResponse{
			Data:   flatData,
			Model:  ctxResBody.Model,
			Detail: ctxResBody.Detail,
			Usage:  ctxResBody.Usage,
		}
	} else {
		// Parse regular embeddings response
		var regularResBody embeddingsResponse
		if err := json.Unmarshal(bodyBytes, &regularResBody); err != nil {
			return nil, errors.Wrapf(err, "unmarshal regular response body. got: %v", string(bodyBytes))
		}

		if res.StatusCode != 200 {
			return nil, errors.New(c.getErrorMessage(res.StatusCode, regularResBody.Detail))
		}

		resBody = &regularResBody
	}

	if len(resBody.Data) == 0 || len(resBody.Data[0].Embedding) == 0 {
		return nil, errors.New("empty embeddings response")
	}

	return resBody, nil
}

func (c *Client) getVectorizationResult(input []string, resBody *embeddingsResponse,
) (*modulecomponents.VectorizationResult[[]float32], int, error) {
	if len(resBody.Data) != len(input) {
		return nil, 0, errors.Errorf("VoyageAI returned %d embeddings for %d inputs", len(resBody.Data), len(input))
	}
	vectors := make([][]float32, len(resBody.Data))
	for i, data := range resBody.Data {
		vectors[i] = data.Embedding
	}

	return &modulecomponents.VectorizationResult[[]float32]{
		Text:       input,
		Dimensions: len(resBody.Data[0].Embedding),
		Vector:     vectors,
	}, modulecomponents.GetTotalTokens(resBody.Usage), nil
}

func (c *Client) getVoyageAIUrl(ctx context.Context, baseURL, model, apiKey string) (string, error) {
	// an explicit header always wins; otherwise the key-based default applies
	// unless the class configures a custom base URL
	if modulecomponents.GetValueFromContext(ctx, "X-Voyageai-Baseurl") == "" {
		baseURL = ResolveBaseURL(baseURL, apiKey)
	}
	passedBaseURL, err := modulecomponents.ValidatedBaseURLFromHeader(ctx, "X-Voyageai-Baseurl", baseURL)
	if err != nil {
		return "", err
	}
	return c.urlBuilder.URL(passedBaseURL, model), nil
}

func (c *Client) getErrorMessage(statusCode int, resBodyError string) string {
	if resBodyError != "" {
		return fmt.Sprintf("connection to VoyageAI failed with status: %d error: %v", statusCode, resBodyError)
	}
	return fmt.Sprintf("connection to VoyageAI failed with status: %d", statusCode)
}

func (c *Client) getApiKey(ctx context.Context) (string, error) {
	if apiKey := modulecomponents.GetValueFromContext(ctx, "X-Voyageai-Api-Key"); apiKey != "" {
		return apiKey, nil
	}
	if c.apiKey != "" {
		return c.apiKey, nil
	}
	return "", errors.New("no api key found " +
		"neither in request header: X-VoyageAI-Api-Key " +
		"nor in environment variable under VOYAGEAI_APIKEY")
}

func (c *Client) GetApiKeyHash(ctx context.Context, cfg moduletools.ClassConfig) [32]byte {
	key, err := c.getApiKey(ctx)
	if err != nil {
		return [32]byte{}
	}
	return sha256.Sum256([]byte(key))
}

func (c *Client) GetVectorizerRateLimit(ctx context.Context, modelRL VoyageRLModel) *modulecomponents.RateLimits {
	rpm, tpm := modulecomponents.GetRateLimitFromContext(ctx, "Voyageai", modelRL.RequestLimit, modelRL.TokenLimit)
	execAfterRequestFunction := func(limits *modulecomponents.RateLimits, tokensUsed int, deductRequest bool) {
		// refresh is after 60 seconds but leave a bit of room for errors. Otherwise, we only deduct the request that just happened
		if limits.LastOverwrite.Add(61 * time.Second).After(time.Now()) {
			if deductRequest {
				limits.RemainingRequests -= 1
			}
			limits.RemainingTokens -= tokensUsed
			return
		}

		limits.RemainingRequests = rpm
		limits.ResetRequests = time.Now().Add(time.Duration(61) * time.Second)
		limits.LimitRequests = rpm
		limits.LastOverwrite = time.Now()

		limits.RemainingTokens = tpm
		limits.LimitTokens = tpm
		limits.ResetTokens = time.Now().Add(time.Duration(61) * time.Second)
	}

	initialRL := &modulecomponents.RateLimits{AfterRequestFunction: execAfterRequestFunction, LastOverwrite: time.Now().Add(-61 * time.Minute)}
	initialRL.ResetAfterRequestFunction(0) // set initial values

	return initialRL
}
