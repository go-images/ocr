// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"errors"
	"testing"
)

// The step cap is checked from the planned shape, before the line is scaled and
// the network run (security review round 1, finding 6): a refused line costs a
// handful of allocations, an accepted one the whole forward pass.
func TestForwardLineMaxRefusesBeforeTheForwardPass(t *testing.T) {
	r, err := New(netFor(false, 1))
	if err != nil {
		t.Fatal(err)
	}
	img := testImage(40, 8, 2) // 40 wide, pooled by 2: 20 steps (TestSyntheticForward)

	if o, err := r.ForwardLineMax(img, 20); err != nil || o.Steps != 20 {
		t.Fatalf("at the cap: %v %v", o, err)
	}
	for name, im := range map[string]*struct{ w, h int }{"native": {40, 8}, "scaled": {80, 16}} {
		g := testImage(im.w, im.h, 4)
		o, err := r.ForwardLineMax(g, 19)
		if !errors.Is(err, ErrBeam) || o != nil {
			t.Errorf("%s: one step over the cap: %v %v", name, o, err)
		}
	}

	refuse := testing.AllocsPerRun(20, func() { _, _ = r.ForwardLineMax(img, 19) })
	forward := testing.AllocsPerRun(20, func() { _, _ = r.ForwardLineMax(img, 20) })
	if refuse > 10 || forward < 3*refuse+10 {
		t.Errorf("a refusal made %.0f allocations, a forward pass %.0f: the cap is not checked first", refuse, forward)
	}

	// Zero means the default cap, which this line is far under.
	if _, err := r.ForwardLineMax(img, 0); err != nil {
		t.Errorf("default cap: %v", err)
	}
	// RecognizeBeam is capped by the default too, and still works.
	if _, err := r.RecognizeBeam(img); err != nil {
		t.Errorf("RecognizeBeam: %v", err)
	}
}
