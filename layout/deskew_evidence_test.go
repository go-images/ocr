// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package layout

import (
	"image"
	"image/color"
	"testing"
)

func inkCount(g *image.Gray, dark uint8) int {
	n := 0
	for _, v := range g.Pix {
		if v <= dark {
			n++
		}
	}
	return n
}

// Sparse pages carry no evidence of a skew: the search then returns an extreme
// angle, and turning the page by it used to push the ink off the canvas.
func TestSparsePagesAreNotStraightened(t *testing.T) {
	cases := map[string]func() *image.Gray{
		"one pixel wide column": func() *image.Gray {
			g := image.NewGray(image.Rect(0, 0, 1, 300))
			for y := range 300 {
				g.SetGray(0, y, color.Gray{0})
			}
			g.SetGray(0, 150, color.Gray{255})
			return g
		},
		"one pixel high row": func() *image.Gray {
			g := image.NewGray(image.Rect(0, 0, 300, 1))
			for x := range 300 {
				g.SetGray(x, 0, color.Gray{0})
			}
			g.SetGray(150, 0, color.Gray{255})
			return g
		},
		"a few specks": func() *image.Gray {
			g := image.NewGray(image.Rect(0, 0, 400, 300))
			for i := range g.Pix {
				g.Pix[i] = 255
			}
			for _, p := range [][2]int{{10, 10}, {380, 20}, {200, 280}, {15, 270}} {
				g.SetGray(p[0], p[1], color.Gray{0})
			}
			return g
		},
		"a short diagonal stroke in a corner": func() *image.Gray {
			g := image.NewGray(image.Rect(0, 0, 600, 400))
			for i := range g.Pix {
				g.Pix[i] = 255
			}
			for i := range 20 {
				g.SetGray(i, 399-i, color.Gray{0})
			}
			return g
		},
	}
	for name, mk := range cases {
		t.Run(name, func(t *testing.T) {
			g := mk()
			want := inkCount(g, 127)
			p, err := Analyze(g, Options{})
			if err != nil {
				t.Fatal(err)
			}
			if p.Angle != 0 {
				t.Errorf("a page without evidence was measured at %.1f degrees", p.Angle)
			}
			if p.Gray.Bounds() != g.Bounds() {
				t.Errorf("page resized: %v", p.Gray.Bounds())
			}
			// The ink is as it was. The page is dark text on a light ground, so a
			// mostly dark input was inverted: its ink is the minority colour.
			got := inkCount(p.Gray, 127)
			if want > len(g.Pix)/2 {
				want = len(g.Pix) - want
			}
			if got != want {
				t.Errorf("ink pixels: %d, want %d", got, want)
			}
		})
	}
}

// A rotation that would lose ink is refused whatever the evidence: ink is kept.
func TestStraightenKeepsTheInk(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 400, 400))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	// A long mark in the corner: turning about the centre throws its ends out.
	for i := range 380 {
		g.SetGray(i, i/20, color.Gray{0})
	}
	p := &Page{Gray: g, Ink: binarise(g)}
	p.turnKeepingInk(10)
	if got, want := inkCount(p.Gray, 127), inkCount(g, 127); got < want*9/10 {
		t.Errorf("ink %d of %d survived the turn", got, want)
	}
	if p.Ink == nil || p.Ink.Bounds() != p.Gray.Bounds() {
		t.Error("ink mask not rebuilt for the page")
	}
}

// The ink bound of skewEvidence holds on both sides: a box wide and high
// enough is not evidence while the ink count is under minSkewInk.
func TestSkewEvidenceInkBound(t *testing.T) {
	mk := func(n int) *image.Gray {
		m := image.NewGray(image.Rect(0, 0, 100, 100))
		// n pixels spread over a 20 wide box, at least 8 high.
		for i := range n {
			m.Pix[(i/20)*m.Stride+i%20] = 255
		}
		return m
	}
	for _, c := range []struct {
		n    int
		want bool
	}{{minSkewInk - 1, false}, {minSkewInk, true}} {
		p := &Page{Ink: mk(c.n)}
		if got := p.skewEvidence(); got != c.want {
			t.Errorf("%d ink pixels: evidence %v, want %v", c.n, got, c.want)
		}
	}
}

// cutAt asserts both sides of its gap bound: a gap under 2 text heights is no
// cut, one of 2 is.
func TestCutAtGapBound(t *testing.T) {
	box := func(y0, y1 int) blob { return blob{box: image.Rect(0, y0, 50, y1)} }
	for _, c := range []struct {
		gap  int
		want bool
	}{{19, false}, {20, true}} {
		cu := &cutter{bs: []blob{box(0, 10), box(10+c.gap, 20+c.gap)}, med: 10}
		ids := []int32{0, 1}
		at, ok := cu.cutAt(ids, ids, false)
		if ok != c.want || (ok && at != 1) {
			t.Errorf("gap %d: at %d ok %v, want ok %v", c.gap, at, ok, c.want)
		}
	}
}

// A page of specks has no component above the size filter, so no line.
func TestSpecksOnlyPageHasNoLine(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 400, 300))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	for _, p := range [][2]int{{10, 10}, {380, 20}, {200, 280}, {15, 270}} {
		g.SetGray(p[0], p[1], color.Gray{0})
	}
	// A recover turns a crash on the empty median into a failed assertion.
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("a page of specks crashed the analysis: %v", r)
		}
	}()
	p, err := Analyze(g, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Lines) != 0 {
		t.Errorf("%d lines on a page of specks", len(p.Lines))
	}
}
