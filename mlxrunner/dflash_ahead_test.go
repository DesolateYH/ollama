package mlxrunner

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

// aheadCountingDraft exposes the real draft's ForwardAhead and counts
// proposals drafted ahead and adopted.
type aheadCountingDraft struct {
	model.BlockSelector
	ahead              dflashAheadModel
	drafted, adoptions int
}

func (d *aheadCountingDraft) ForwardAhead(b *batch.Batch, count *mlx.Array, caches []cache.Layer) (*mlx.Array, []*mlx.Array, []*mlx.Array) {
	d.drafted++
	return d.ahead.ForwardAhead(b, count, caches)
}

func (d *aheadCountingDraft) CommitContext(offset, rows int, keys, values []*mlx.Array, caches []cache.Layer) {
	d.adoptions++
	d.ahead.CommitContext(offset, rows, keys, values, caches)
}

// aheadHiddenDraft hides ForwardAhead, so every round drafts the usual way.
type aheadHiddenDraft struct{ model.BlockSelector }

func runAheadRequest(t *testing.T, r *Runner, prompt string, count int, temperature float32) string {
	t.Helper()
	request := rippleRunnerRequest(t, r, prompt, count)
	request.SamplerOpts.Logprobs, request.SamplerOpts.TopLogprobs = false, 0
	request.SamplerOpts.Temperature = temperature
	if temperature > 0 {
		request.SamplerOpts.TopK = 5
	}
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	request.Ctx = ctx
	if err := runRippleScheduledRequest(r, request); err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	for response := range request.Responses {
		if response.Error != nil {
			t.Fatal(*response.Error)
		}
		text.WriteString(response.Content)
	}
	if text.Len() != count {
		t.Fatalf("generated %q, want %d tokens", text.String(), count)
	}
	return text.String()
}

func liveArrays(t *testing.T) (live int) {
	t.Helper()
	mlxtest.Run(t, func(t *mlxtest.T) { live = mlx.LiveArrays() })
	return live
}

// A proposal drafted behind the verification changes nothing the request
// sees: greedy and seeded outputs match drafting after it, budget tails
// included, and the runner holds no more arrays afterwards.
func TestDFlashAheadMatchesDraftingAfter(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	for _, cut := range []bool{false, true} {
		for _, temperature := range []float32{0, 0.9} {
			t.Run(fmt.Sprintf("cut=%v/temperature=%v", cut, temperature), func(t *testing.T) {
				ahead := loadRippleRunner(t, name)
				counter := &aheadCountingDraft{BlockSelector: ahead.spec.draft.(model.BlockSelector), ahead: ahead.spec.draft.(dflashAheadModel)}
				ahead.spec.draft, ahead.spec.confidenceCut = counter, cut
				after := loadRippleRunner(t, name)
				after.spec.draft, after.spec.confidenceCut = &aheadHiddenDraft{after.spec.draft.(model.BlockSelector)}, cut

				for _, prompt := range []string{"abcdefghi", "cbacbacba"} {
					for _, count := range []int{3, 12, 40} {
						if got, want := runAheadRequest(t, ahead, prompt, count, temperature), runAheadRequest(t, after, prompt, count, temperature); got != want {
							t.Errorf("prompt %q budget %d: drafted ahead %q, drafted after %q", prompt, count, got, want)
						}
					}
				}
				if counter.drafted == 0 || counter.adoptions != counter.drafted {
					t.Fatalf("drafted ahead %d, adopted %d", counter.drafted, counter.adoptions)
				}

				// The first repeats settle the prefix cache's entries.
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				live := liveArrays(t)
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				if got := liveArrays(t); got != live {
					t.Fatalf("live arrays %d after a repeated request, want %d", got, live)
				}
			})
		}
	}
}
