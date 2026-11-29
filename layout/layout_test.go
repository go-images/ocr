// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package layout

import (
	"errors"
	"image"
	"image/color"
	"image/draw"
	"math"
	"testing"

	"github.com/go-images/images/ops"

	"github.com/go-images/ocr/internal/pagegen"
)

const para1 = "The quick brown fox jumps over the lazy dog while the"
const para2 = "morning sun rises slowly above the quiet green hills"

func lines(prefix string, n int) []string {
	var out []string
	for i := 0; i < n; i++ {
		if i%2 == 0 {
			out = append(out, prefix+para1)
		} else {
			out = append(out, prefix+para2)
		}
	}
	return out
}

func render(t *testing.T, w, h int, blocks ...pagegen.Text) (*image.Gray, []pagegen.Box) {
	t.Helper()
	g, boxes, err := pagegen.Render(w, h, 24, blocks)
	if err != nil {
		t.Fatal(err)
	}
	return g, boxes
}

// match reports that every expected box is covered by exactly one found line
// (at least 80 % of the expected area inside it, and the line no taller than
// twice the expected box), in the same order.
func match(t *testing.T, got []Line, want []pagegen.Box) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d lines found, %d expected: %v", len(got), len(want), got)
	}
	for i, w := range want {
		in := got[i].Box.Intersect(w.Rect)
		if in.Dx()*in.Dy()*5 < w.Rect.Dx()*w.Rect.Dy()*4 || got[i].Box.Dy() > 2*w.Rect.Dy() {
			t.Errorf("line %d: found %v, expected %v (%q)", i, got[i].Box, w.Rect, w.Text)
		}
	}
}

func TestOneColumn(t *testing.T) {
	g, want := render(t, 900, 700,
		pagegen.Text{X: 60, Y: 50, Lines: lines("", 6)},
		pagegen.Text{X: 60, Y: 400, Lines: lines("", 4)})
	for _, psm := range []int{0, PSMAuto, PSMBlock} {
		p, err := Analyze(g, Options{PSM: psm})
		if err != nil {
			t.Fatal(err)
		}
		match(t, p.Lines, want)
	}
}

func TestTwoColumns(t *testing.T) {
	left := pagegen.Text{X: 40, Y: 120, Lines: lines("L ", 8)}
	right := pagegen.Text{X: 720, Y: 120, Lines: lines("R ", 8)}
	title := pagegen.Text{X: 40, Y: 30, Lines: []string{"A Title Across The Whole Page"}}
	g, boxes := render(t, 1340, 600, title, left, right)
	p, err := Analyze(g, Options{})
	if err != nil {
		t.Fatal(err)
	}
	// reading order: the title, the whole left column, the whole right one.
	match(t, p.Lines, boxes)
	blocks := map[int]bool{}
	for _, l := range p.Lines {
		blocks[l.Block] = true
	}
	if len(blocks) != 3 {
		t.Errorf("%d blocks, want 3 (title, left, right)", len(blocks))
	}
	// PSM 6 takes the page as one block, so the rows are the lines across.
	p6, err := Analyze(g, Options{PSM: PSMBlock})
	if err != nil {
		t.Fatal(err)
	}
	if len(p6.Lines) >= len(p.Lines) {
		t.Errorf("PSM 6 found %d lines, PSM 3 %d", len(p6.Lines), len(p.Lines))
	}
}

func TestLightOnDark(t *testing.T) {
	g, want := render(t, 900, 400, pagegen.Text{X: 60, Y: 50, Lines: lines("", 4)})
	inv := image.NewGray(g.Rect)
	for i, v := range g.Pix {
		inv.Pix[i] = 255 - v
	}
	p, err := Analyze(inv, Options{})
	if err != nil {
		t.Fatal(err)
	}
	match(t, p.Lines, want)
	if p.Gray.GrayAt(0, 0).Y != 255 {
		t.Error("the page was not turned dark on light")
	}
}

func TestSkewed(t *testing.T) {
	g, want := render(t, 900, 600, pagegen.Text{X: 60, Y: 80, Lines: lines("", 8)})
	inv := image.NewGray(g.Rect)
	for i, v := range g.Pix {
		inv.Pix[i] = 255 - v
	}
	rot := ops.Rotate(inv, 2, false) // 2 degrees counter-clockwise
	tilted := image.NewGray(g.Rect)
	for y := 0; y < g.Rect.Dy(); y++ {
		for x := 0; x < g.Rect.Dx(); x++ {
			tilted.Pix[y*tilted.Stride+x] = 255 - rot.Pix[y*rot.Stride+4*x]
		}
	}
	p, err := Analyze(tilted, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Angle < 1.5 || p.Angle > 2.5 {
		t.Errorf("skew measured %.2f, drew 2", p.Angle)
	}
	if len(p.Lines) != len(want) {
		t.Fatalf("%d lines, want %d", len(p.Lines), len(want))
	}
	for i, l := range p.Lines {
		// The rotation is about the centre, so only the height is checked.
		if l.Box.Dy() > 2*want[i].Rect.Dy() {
			t.Errorf("line %d is %d tall, drawn %d", i, l.Box.Dy(), want[i].Rect.Dy())
		}
	}
	if p.Gray.GrayAt(1, 1).Y < 200 {
		t.Error("the corner left by the rotation is not paper")
	}
	// Straightening off leaves the page alone.
	off, err := Analyze(tilted, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	if off.Angle != 0 {
		t.Errorf("angle %v with straightening off", off.Angle)
	}
}

func TestFrameAndRuleAreNotText(t *testing.T) {
	g, want := render(t, 900, 500, pagegen.Text{X: 80, Y: 60, Lines: lines("", 5)})
	black := color.Gray{0}
	for x := 10; x < 890; x++ { // a frame around the page and a rule under the text
		g.SetGray(x, 10, black)
		g.SetGray(x, 489, black)
		g.SetGray(x, 400, black)
	}
	for y := 10; y < 490; y++ {
		g.SetGray(10, y, black)
		g.SetGray(889, y, black)
	}
	p, err := Analyze(g, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	match(t, p.Lines, want)
}

func TestSpecksAreNotText(t *testing.T) {
	g, want := render(t, 900, 400, pagegen.Text{X: 60, Y: 100, Lines: lines("", 4)})
	g.SetGray(5, 5, color.Gray{0})
	g.SetGray(850, 380, color.Gray{0})
	g.SetGray(851, 380, color.Gray{0})
	p, err := Analyze(g, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	match(t, p.Lines, want)
}

func TestSingleLineMode(t *testing.T) {
	g, want := render(t, 900, 100, pagegen.Text{X: 20, Y: 30, Lines: []string{para1}})
	p, err := Analyze(g, Options{PSM: PSMLine})
	if err != nil {
		t.Fatal(err)
	}
	match(t, p.Lines, want)
	blank := image.NewGray(image.Rect(0, 0, 50, 50))
	draw.Draw(blank, blank.Rect, image.NewUniform(color.Gray{255}), image.Point{}, draw.Src)
	if p, err := Analyze(blank, Options{PSM: PSMLine}); err != nil || len(p.Lines) != 0 {
		t.Errorf("blank page: %v %v", p, err)
	}
}

func TestBlankPage(t *testing.T) {
	blank := image.NewGray(image.Rect(0, 0, 100, 100))
	draw.Draw(blank, blank.Rect, image.NewUniform(color.Gray{255}), image.Point{}, draw.Src)
	p, err := Analyze(blank, Options{})
	if err != nil || len(p.Lines) != 0 {
		t.Errorf("blank page: %v %v", p, err)
	}
}

func TestNonZeroOriginAndColour(t *testing.T) {
	g, want := render(t, 900, 400, pagegen.Text{X: 60, Y: 50, Lines: lines("", 3)})
	rgba := image.NewRGBA(image.Rect(100, 200, 100+900, 200+400))
	for y := 0; y < 400; y++ {
		for x := 0; x < 900; x++ {
			v := g.GrayAt(x, y).Y
			rgba.SetRGBA(100+x, 200+y, color.RGBA{v, v, v, 255})
		}
	}
	p, err := Analyze(rgba, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	match(t, p.Lines, want)
	// An *image.Gray with a non-zero origin takes the copying path too.
	sub := image.NewGray(image.Rect(7, 9, 7+900, 9+400))
	for y := 0; y < 400; y++ {
		copy(sub.Pix[y*sub.Stride:y*sub.Stride+900], g.Pix[y*g.Stride:y*g.Stride+900])
	}
	p2, err := Analyze(sub, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	match(t, p2.Lines, want)
}

func TestRefusals(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 100, 100))
	for name, tc := range map[string]struct {
		img  image.Image
		opt  Options
		want error
	}{
		"negative limit":  {g, Options{Limits: Limits{MaxLines: -1}}, ErrOptions},
		"bad mode":        {g, Options{PSM: 5}, ErrOptions},
		"nan threshold":   {g, Options{DeskewThreshold: nan()}, ErrOptions},
		"empty":           {image.NewGray(image.Rect(0, 0, 0, 0)), Options{}, ErrOptions},
		"too many pixels": {g, Options{Limits: Limits{MaxPixels: 99}}, ErrLimit},
	} {
		if _, err := Analyze(tc.img, tc.opt); !errors.Is(err, tc.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestLimits(t *testing.T) {
	g, _ := render(t, 900, 600, pagegen.Text{X: 60, Y: 50, Lines: lines("", 6)})
	if _, err := Analyze(g, Options{DeskewThreshold: -1, Limits: Limits{MaxLines: 3}}); !errors.Is(err, ErrLimit) {
		t.Errorf("lines: %v", err)
	}
	if _, err := Analyze(g, Options{DeskewThreshold: -1, Limits: Limits{MaxComponents: 5}}); !errors.Is(err, ErrLimit) {
		t.Errorf("components: %v", err)
	}
	title := pagegen.Text{X: 40, Y: 30, Lines: []string{"A Title Across The Whole Page"}}
	left := pagegen.Text{X: 40, Y: 120, Lines: lines("L ", 8)}
	right := pagegen.Text{X: 720, Y: 120, Lines: lines("R ", 8)}
	three, _ := render(t, 1340, 600, title, left, right)
	// a title and two columns need two cuts
	if _, err := Analyze(three, Options{DeskewThreshold: -1, Limits: Limits{MaxCuts: 1}}); !errors.Is(err, ErrLimit) {
		t.Errorf("cuts: %v", err)
	}
	if _, err := Analyze(three, Options{DeskewThreshold: -1, Limits: Limits{MaxCuts: 2}}); err != nil {
		t.Errorf("two cuts must do: %v", err)
	}
}

func nan() float64 { return math.NaN() }
