// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package layout

import (
	"image"
	"testing"
)

// pageFrom builds a small grey page from fuzz bytes: two bytes of size, the
// rest of the pixels (repeated), so that every input is a valid page.
func pageFrom(data []byte) (*image.Gray, bool) {
	if len(data) < 3 {
		return nil, false
	}
	w, h := int(data[0])%96+1, int(data[1])%96+1
	g := image.NewGray(image.Rect(0, 0, w, h))
	body := data[2:]
	for i := range g.Pix {
		g.Pix[i] = body[i%len(body)]
	}
	return g, true
}

// FuzzAnalyze feeds arbitrary small pages, in every mode, under tight limits:
// it must neither panic nor return a line outside the page. The pages are at
// most 96x96, so the run is bounded whatever the bytes; the limits are set low
// so that the refusal paths are reached too.
func FuzzAnalyze(f *testing.F) {
	f.Add([]byte{40, 30, 255, 255, 0, 255, 255, 255, 0, 0})
	f.Add([]byte{95, 95, 0})
	f.Add([]byte{95, 95, 255})
	f.Add([]byte{64, 64, 0, 255, 255, 255, 255, 0, 255, 255})
	f.Add([]byte{3, 90, 0, 255})
	f.Fuzz(func(t *testing.T, data []byte) {
		g, ok := pageFrom(data)
		if !ok {
			return
		}
		for _, psm := range []int{PSMAuto, PSMBlock, PSMLine} {
			p, err := Analyze(g, Options{PSM: psm, Limits: Limits{MaxPixels: 1 << 14, MaxComponents: 64, MaxLines: 16, MaxCuts: 8}})
			if err != nil {
				continue
			}
			b := p.Gray.Bounds()
			for _, l := range p.Lines {
				if l.Box.Empty() || !l.Box.In(b) {
					t.Fatalf("psm %d: line %v outside %v", psm, l.Box, b)
				}
			}
			if len(p.Lines) > 16 {
				t.Fatalf("psm %d: %d lines over the limit", psm, len(p.Lines))
			}
		}
	})
}
