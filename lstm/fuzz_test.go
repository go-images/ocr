// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"image"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

// Limits on what one fuzz iteration may spend, far under the run's budget: a
// hostile model that fits MaxWork still must not be run a million times, nor
// ask a fuzz worker for gigabytes.
const (
	fuzzMaxWork  = 1 << 28
	fuzzMaxElems = 1 << 24
)

// FuzzRecognize drives Parse, New and Recognize on a 1x1 image. Nothing may
// panic and nothing may hang: every input is either refused with an error or
// recognised. The corpus (testdata/fuzz/FuzzRecognize) holds the models of the
// security review and the FuzzParse corpus; `go test -tags corpus -run
// TestWriteFuzzCorpus ./lstm` regenerates it.
//
// Run it under a memory limit:
//
//	GOMEMLIMIT=1GiB go test -fuzz FuzzRecognize -fuzztime 60s ./lstm
func FuzzRecognize(f *testing.F) {
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := traineddata.Parse(data)
		if err != nil {
			return
		}
		r, err := New(m)
		if err != nil {
			return
		}
		img := image.NewGray(image.Rect(0, 0, 1, 1))
		var c cost
		h := r.InputHeight()
		if _, err := planOf(r.net, extent{h, scaledWidth(1, 1, h), 1}, &c); err != nil || c.work > fuzzMaxWork || c.elems > fuzzMaxElems {
			return // refused by the budget, or legal but too heavy to run in a loop
		}
		_, _ = r.Recognize(img)
	})
}
