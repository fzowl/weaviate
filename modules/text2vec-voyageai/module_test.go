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

package modvoyageai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/weaviate/weaviate/entities/moduletools"
	"github.com/weaviate/weaviate/modules/text2vec-voyageai/ent"
	"github.com/weaviate/weaviate/usecases/modulecomponents/clients/voyageai"
)

type modelConfig struct {
	moduletools.ClassConfig
	model string
}

func (c modelConfig) Class() map[string]interface{} {
	return map[string]interface{}{"model": c.model}
}

func (c modelConfig) ClassByModuleName(string) map[string]interface{} {
	return map[string]interface{}{"model": c.model}
}

func TestMaxTokensPerBatch(t *testing.T) {
	// per-request token limits from https://docs.voyageai.com/docs/embeddings and
	// https://docs.voyageai.com/docs/contextualized-chunk-embeddings
	tests := map[string]int{
		"voyage-4-lite":    1_000_000,
		"voyage-3.5-lite":  1_000_000,
		"voyage-4":         320_000,
		"voyage-3.5":       320_000,
		"voyage-4-large":   120_000,
		"voyage-3-large":   120_000,
		"voyage-code-3":    120_000,
		"voyage-finance-2": 120_000,
		"voyage-law-2":     120_000,
		"voyage-context-4": 120_000,
		"voyage-context-3": 120_000,
		"voyage-unknown-1": 120_000, // unknown models get the smallest limit
	}
	for model, want := range tests {
		t.Run(model, func(t *testing.T) {
			assert.Equal(t, want, batchSettings.MaxTokensPerBatch(modelConfig{model: model}))
		})
	}
}

func TestDefaultBaseURLMatchesClient(t *testing.T) {
	// the class default is persisted into class configs; the client treats exactly
	// this value as "not configured" when it picks the host from the API key
	assert.Equal(t, voyageai.DefaultBaseURL, ent.DefaultBaseURL)
}
