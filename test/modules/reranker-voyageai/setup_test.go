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

package test

import (
	"context"
	"os"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/weaviate/weaviate/test/docker"
)

func TestRerankerVoyageAI(t *testing.T) {
	apiKey := os.Getenv("VOYAGEAI_APIKEY")
	if apiKey == "" {
		t.Skip("skipping, VOYAGEAI_APIKEY environment variable not present")
	}
	ctx := context.Background()
	compose, err := createSingleNodeEnvironment(ctx, apiKey)
	require.NoError(t, err)
	defer func() {
		require.NoError(t, compose.Terminate(ctx))
	}()
	endpoint := compose.GetWeaviate().URI()

	t.Run("reranker-voyageai", testRerankerVoyageAI(endpoint))
}

func createSingleNodeEnvironment(ctx context.Context, apiKey string,
) (compose *docker.DockerCompose, err error) {
	// text2vec-voyageai is enabled only so that VOYAGEAI_APIKEY reaches the server,
	// the reranker reads the same variable
	compose, err = docker.New().
		WithText2VecModel2Vec().
		WithText2VecVoyageAI(apiKey).
		WithRerankerVoyageAI().
		WithWeaviate().
		Start(ctx)
	return compose, err
}
