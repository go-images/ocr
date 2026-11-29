// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package ocr

import (
	"context"
	"image"
	"sync"
	"testing"

	"github.com/go-images/ocr/lstm"
)

var (
	fuzzOnce sync.Once
	fuzzRec  *lstm.Recognizer
)

// FuzzRecognize runs the whole page path on arbitrary small pages, under tight
// limits: no panic, and every word box inside the page. Pages are at most 80x80
// and the limits bound the words and the network columns, so a run is bounded.
func FuzzRecognize(f *testing.F) {
	f.Add([]byte{40, 30, 255, 255, 0, 255, 255, 255, 0, 0})
	f.Add([]byte{79, 79, 0})
	f.Add([]byte{60, 40, 255, 0, 0, 0, 255, 255, 0, 255})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 3 {
			return
		}
		fuzzOnce.Do(func() { fuzzRec, _ = loadRec(t) })
		if fuzzRec == nil {
			t.Skip("model unavailable")
		}
		rec := fuzzRec
		w, h := int(data[0])%80+1, int(data[1])%80+1
		g := image.NewGray(image.Rect(0, 0, w, h))
		for i := range g.Pix {
			g.Pix[i] = data[2+i%(len(data)-2)]
		}
		for _, psm := range []int{PSMAuto, PSMLine} {
			p, err := Recognize(context.Background(), rec, g, Options{PSM: psm, Limits: Limits{MaxWords: 32, MaxColumns: 4096, MaxBeamSteps: 512}})
			if err != nil {
				continue
			}
			for _, wd := range p.Words {
				if wd.Box.Empty() || !wd.Box.In(p.Bounds) {
					t.Fatalf("word %q box %v outside %v", wd.Text, wd.Box, p.Bounds)
				}
			}
		}
	})
}
