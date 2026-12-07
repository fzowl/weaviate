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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/weaviate/weaviate/test/helper"
	graphqlhelper "github.com/weaviate/weaviate/test/helper/graphql"
	"github.com/weaviate/weaviate/test/helper/sample-schema/books"
)

func testRerankerVoyageAI(host string) func(t *testing.T) {
	return func(t *testing.T) {
		helper.SetupClient(host)

		tests := []struct {
			name  string
			model string
		}{
			{name: "rerank-3", model: "rerank-3"},
			{name: "rerank-3-lite", model: "rerank-3-lite"},
			{name: "rerank-2.5", model: "rerank-2.5"},
			{name: "rerank-2.5-lite", model: "rerank-2.5-lite"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				booksClass := books.ClassModel2VecVectorizer()
				booksClass.ModuleConfig.(map[string]any)["reranker-voyageai"] = map[string]any{"model": tt.model}
				helper.CreateClass(t, booksClass)
				defer helper.DeleteClass(t, booksClass.Class)

				for _, book := range books.Objects() {
					helper.CreateObject(t, book)
					helper.AssertGetObjectEventually(t, book.Class, book.ID)
				}

				query := `
				{
					Get {
						Books{
							title
							_additional{
								id
								rerank(property:"description", query: "Who is the author of Dune?") {
									score
								}
							}
						}
					}
				}`
				result := graphqlhelper.AssertGraphQL(t, helper.RootAuth, query)
				booksResponse := result.Get("Get", "Books").AsSlice()
				require.NotEmpty(t, booksResponse)
				first, ok := booksResponse[0].(map[string]any)
				require.True(t, ok)
				additional, ok := first["_additional"].(map[string]any)
				require.True(t, ok)
				assert.Equal(t, books.Dune.String(), additional["id"])
				rerank, ok := additional["rerank"].([]any)
				require.True(t, ok)
				score, ok := rerank[0].(map[string]any)
				require.True(t, ok)
				assert.NotNil(t, score["score"])
			})
		}

		t.Run("unknown model returns the API error", func(t *testing.T) {
			booksClass := books.ClassModel2VecVectorizer()
			booksClass.ModuleConfig.(map[string]any)["reranker-voyageai"] = map[string]any{"model": "rerank-does-not-exist"}
			helper.CreateClass(t, booksClass)
			defer helper.DeleteClass(t, booksClass.Class)

			for _, book := range books.Objects() {
				helper.CreateObject(t, book)
				helper.AssertGetObjectEventually(t, book.Class, book.ID)
			}

			query := `
			{
				Get {
					Books{
						title
						_additional{
							rerank(property:"description", query: "Who is the author of Dune?") {
								score
							}
						}
					}
				}
			}`
			resp, err := graphqlhelper.QueryGraphQL(t, helper.RootAuth, "", query, nil)
			require.NoError(t, err)
			require.NotEmpty(t, resp.Errors)
			assert.Contains(t, resp.Errors[0].Message, "is not supported")
		})
	}
}
