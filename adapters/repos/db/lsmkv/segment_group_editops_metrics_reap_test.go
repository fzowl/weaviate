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

package lsmkv

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/require"

	"github.com/weaviate/weaviate/entities/cyclemanager"
	"github.com/weaviate/weaviate/usecases/monitoring"
)

// blockingTransformer returns a transformer factory that parks on `entered` for
// its first value and then waits for `release`, so a cleanup pass can be held
// mid-rewrite with the cycle callback observably RUNNING.
func blockingTransformer(entered chan<- struct{}, release <-chan struct{}) OpTransformerFactory {
	var signalled bool
	return func(className string, ops []ActiveOp) func([]byte) ([]byte, error) {
		return func(v []byte) ([]byte, error) {
			if !signalled {
				signalled = true
				close(entered)
				<-release
			}
			return append([]byte("X:"), v...), nil
		}
	}
}

// TestEditOpsMetrics_ReapSurvivesAFailedUnregister is the real-condition version
// of the failure-path reap. Driving the shutdown with a cancelled context and a
// NOOP callback group reproduces the error VALUE while excluding the condition
// that produces it, and that gap hid a live bug: cyclemanager rolls the abort
// mark back when Unregister times out, so a shutdown that fails there leaves the
// callback fully operational AND skips editOps.Close(). The pass then runs to
// completion and republishes over the series the reap just deleted — and no
// second reap ever comes, because a torn shard is never retried.
//
// So this uses a real callback group, a real cycle manager, and a transformer
// that parks mid-rewrite, and asserts the series stay gone after the pass
// finishes.
func TestEditOpsMetrics_ReapSurvivesAFailedUnregister(t *testing.T) {
	ctx := context.Background()
	logger, _ := test.NewNullLogger()

	entered := make(chan struct{})
	release := make(chan struct{})

	compactionCallbacks := cyclemanager.NewCallbackGroup("compaction", logger, 1)
	bucket, err := NewBucketCreator().NewBucket(ctx, t.TempDir(), t.TempDir(), logger, nil,
		compactionCallbacks, cyclemanager.NewCallbackGroupNoop(),
		WithStrategy(StrategyReplace), WithSegmentsCleanupInterval(time.Hour))
	require.NoError(t, err)
	bucket.SetMemtableThreshold(1e9)
	bucket.disk.editOps = newSegmentEditOpsWithLookup(bucket.disk.dir, "TestClass",
		staticResolver(map[OpType]OpTransformerFactory{
			OpTypeRemoveTargetVectors: blockingTransformer(entered, release),
		}))

	require.NoError(t, bucket.Put([]byte("k1"), []byte("v1")))
	require.NoError(t, bucket.FlushAndSwitch())

	const className = "EditOpsFailedUnregisterClass"
	m, err := NewMetrics(monitoring.GetMetrics(), className, "shardA")
	require.NoError(t, err)
	bucket.disk.metrics = m

	require.NoError(t, bucket.disk.editOps.RegisterOp("op1",
		OpDescriptor{Type: OpTypeRemoveTargetVectors, CreatedAt: 1}))
	require.NoError(t, bucket.disk.editOps.SnapshotSegments("op1", segIDsOf(bucket)))

	cycle := cyclemanager.NewManager("editops-reap-test",
		cyclemanager.NewFixedTicker(10*time.Millisecond), compactionCallbacks.CycleCallback, logger)
	cycle.Start()
	defer cycle.StopAndWait(ctx)

	// The pass is now inside the transformer and the callback is RUNNING, which
	// is what makes the Unregister below time out for the production reason.
	<-entered

	shutdownCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
	defer cancel()
	require.Error(t, bucket.disk.shutdown(shutdownCtx),
		"precondition: Unregister must fail while the callback is running")

	// Let the held pass finish. Its deferred refresh is exactly the republish
	// this guards against, and the sidecar is still open because the failed
	// shutdown never reached editOps.Close().
	close(release)
	require.Eventually(t, func() bool {
		pending, err := bucket.disk.editOps.Pending("op1")
		return err == nil && len(pending) == 0
	}, 5*time.Second, 10*time.Millisecond, "the pass must run to completion after the failed shutdown")

	for _, fam := range []string{editOpsActiveFam, editOpsPendingFam, editOpsOwedFam} {
		_, ok := gaugeValue(t, prometheus.DefaultGatherer, fam, opTypeLabels(className))
		require.False(t, ok, "%s was republished after the reap", fam)
	}
	_, ok := gaugeValue(t, prometheus.DefaultGatherer, editOpsPendingFam, opIDLabels(className, "op1"))
	require.False(t, ok, "pending series was republished after the reap")
	_, ok = gaugeValue(t, prometheus.DefaultGatherer, editOpsOwedFam, opIDLabels(className, "op1"))
	require.False(t, ok, "owed series was republished after the reap")
}

// TestEditOpsMetrics_ReapSurvivesASidecarRemoval pins the second way a reap gets
// undone. Deleting the last op removes the sidecar file, after which
// MetricsSnapshot reads empty WITHOUT returning an error — indistinguishable
// from a healthy empty sidecar. A refresh landing there republishes a
// zero-valued active child over the reaped series, which then sticks forever.
func TestEditOpsMetrics_ReapSurvivesASidecarRemoval(t *testing.T) {
	bucket, editOps := newReplaceBucketWithEditOps(t, prefixTransformer)
	require.NoError(t, bucket.Put([]byte("k1"), []byte("v1")))
	require.NoError(t, bucket.FlushAndSwitch())

	const className = "EditOpsSidecarRemovalClass"
	installEditOpsMetrics(t, bucket, className)

	require.NoError(t, bucket.RegisterEditOp("op1",
		OpDescriptor{Type: OpTypeRemoveTargetVectors, CreatedAt: 1}))
	_, ok := gaugeValue(t, prometheus.DefaultGatherer, editOpsActiveFam, opTypeLabels(className))
	require.True(t, ok, "precondition: the shard is publishing")

	bucket.disk.reapEditOpsMetrics()

	// Drain and delete the only op, which removes the sidecar file underneath.
	segs := segIDsOf(bucket)
	require.NoError(t, editOps.MarkSegmentDone("op1", segs[0]))
	deleted, _, _, err := bucket.DeleteEditOpIfDrained("op1")
	require.NoError(t, err)
	require.True(t, deleted)

	_, ok = gaugeValue(t, prometheus.DefaultGatherer, editOpsActiveFam, opTypeLabels(className))
	require.False(t, ok, "a removed sidecar must not resurrect the reaped active series")
}

// TestEditOpsMetrics_DiscardedSegmentGroupLeavesNoSeries pins the third way a
// reap gets undone, and drives the real construction path rather than calling
// the reap by hand. recoverEditOps publishes on its own failure by design — a
// shard whose drop is stalled is exactly what the gauges are for — but a segment
// group that fails to CONSTRUCT is discarded, and a discarded group never
// reaches shutdown, so nothing else would ever reap what it published.
//
// The injected failure is a cleanup.db path that bolt cannot open, which lands
// in newSegmentCleaner immediately after recovery.
func TestEditOpsMetrics_DiscardedSegmentGroupLeavesNoSeries(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	logger, _ := test.NewNullLogger()

	const className = "EditOpsDiscardedGroupClass"
	newMetrics := func(t *testing.T) *Metrics {
		t.Helper()
		m, err := NewMetrics(monitoring.GetMetrics(), className, "shardA")
		require.NoError(t, err)
		return m
	}
	open := func(t *testing.T) (*Bucket, error) {
		t.Helper()
		return NewBucketCreator().NewBucket(ctx, dir, dir, logger, newMetrics(t),
			cyclemanager.NewCallbackGroupNoop(), cyclemanager.NewCallbackGroupNoop(),
			WithStrategy(StrategyReplace), WithClassName(className),
			WithSegmentsCleanupInterval(time.Hour))
	}

	// A first, healthy instance leaves a sidecar holding one armed op, so the
	// reopen below has something to recover and publish.
	bucket, err := open(t)
	require.NoError(t, err)
	bucket.SetMemtableThreshold(1e9)
	require.NoError(t, bucket.Put([]byte("k1"), []byte("v1")))
	require.NoError(t, bucket.FlushAndSwitch())
	require.NoError(t, bucket.RegisterEditOp("op1",
		OpDescriptor{Type: OpTypeRemoveTargetVectors, CreatedAt: 1}))
	_, ok := gaugeValue(t, prometheus.DefaultGatherer, editOpsActiveFam, opTypeLabels(className))
	require.True(t, ok, "precondition: the healthy instance publishes")
	require.NoError(t, bucket.Shutdown(ctx))

	// Break the cleaner's bolt file: a directory in its place makes bolt.Open
	// fail, which fails newSegmentGroup just after recoverEditOps has published.
	cleanupDB := filepath.Join(dir, cleanupDbFileName)
	require.NoError(t, os.Remove(cleanupDB))
	require.NoError(t, os.Mkdir(cleanupDB, 0o755))

	_, err = open(t)
	require.Error(t, err, "precondition: construction must fail after recovery")

	_, ok = gaugeValue(t, prometheus.DefaultGatherer, editOpsActiveFam, opTypeLabels(className))
	require.False(t, ok, "a discarded segment group must leave no series behind")
	_, ok = gaugeValue(t, prometheus.DefaultGatherer, editOpsOwedFam, opIDLabels(className, "op1"))
	require.False(t, ok)
}
