// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package layout

import (
	"bytes"
	"errors"
	"image"
	"testing"

	"github.com/go-images/images/ops"

	"github.com/go-images/ocr/internal/pagegen"
)

// tilt turns a dark-on-light page by deg degrees, the corners staying paper.
func tilt(g *image.Gray, deg float64) *image.Gray {
	inv := image.NewGray(g.Rect)
	for i, v := range g.Pix {
		inv.Pix[i] = 255 - v
	}
	rot := ops.Rotate(inv, deg, false)
	out := image.NewGray(g.Rect)
	for y := 0; y < g.Rect.Dy(); y++ {
		for x := 0; x < g.Rect.Dx(); x++ {
			out.Pix[y*out.Stride+x] = 255 - rot.Pix[y*rot.Stride+4*x]
		}
	}
	return out
}

func TestSingleLineModeKeepsTwoRowsTogether(t *testing.T) {
	g, want := render(t, 900, 300, pagegen.Text{X: 60, Y: 40, Lines: lines("", 2)})
	p, err := Analyze(g, Options{PSM: PSMLine})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Lines) != 1 {
		t.Fatalf("%d lines in line mode, want 1", len(p.Lines))
	}
	if got := p.Lines[0].Box; got.Dy() < want[1].Rect.Max.Y-want[0].Rect.Min.Y-4 {
		t.Errorf("the one line is %v, it must span both rows %v %v", got, want[0].Rect, want[1].Rect)
	}
}

func TestInkBoundsOfNothing(t *testing.T) {
	m := image.NewGray(image.Rect(0, 0, 20, 10))
	if got := inkBounds(m, m.Bounds()); got != (image.Rectangle{}) {
		t.Errorf("blank region: %v, want the zero rectangle", got)
	}
	m.Pix[3*m.Stride+5] = 255
	if got, want := inkBounds(m, m.Bounds()), image.Rect(5, 3, 6, 4); got != want {
		t.Errorf("one pixel: %v, want %v", got, want)
	}
}

func TestSkewBeyondTheRangeLeavesThePage(t *testing.T) {
	g, _ := render(t, 900, 600, pagegen.Text{X: 60, Y: 80, Lines: lines("", 8)})
	steep := tilt(g, 12)
	p, err := Analyze(steep, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Angle != 0 {
		t.Errorf("angle %v, want 0 when the skew is beyond the search range", p.Angle)
	}
	if !bytes.Equal(p.Gray.Pix, steep.Pix) {
		t.Error("the page was rotated although its skew could not be measured")
	}
}

func TestSkewUnderTheThresholdIsReportedNotApplied(t *testing.T) {
	g, _ := render(t, 900, 600, pagegen.Text{X: 60, Y: 80, Lines: lines("", 8)})
	slight := tilt(g, 1.5)
	p, err := Analyze(slight, Options{DeskewThreshold: 5})
	if err != nil {
		t.Fatal(err)
	}
	if p.Angle < 1 || p.Angle > 2 {
		t.Errorf("angle %v, want about 1.5", p.Angle)
	}
	if !bytes.Equal(p.Gray.Pix, slight.Pix) {
		t.Error("a skew under the threshold was applied")
	}
	rotated, err := Analyze(slight, Options{DeskewThreshold: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(rotated.Gray.Pix, slight.Pix) {
		t.Error("a skew over the threshold was not applied")
	}
}

func TestSmearPassErrorIsReturned(t *testing.T) {
	g, _ := render(t, 900, 300, pagegen.Text{X: 60, Y: 40, Lines: lines("", 2)})
	boom := errors.New("boom")
	calls := 0
	defer func(f func(*image.Gray, ops.ComponentOptions) ([]ops.Component, error)) { label = f }(label)
	real := label
	label = func(m *image.Gray, o ops.ComponentOptions) ([]ops.Component, error) {
		if calls++; calls == 2 {
			return nil, boom
		}
		return real(m, o)
	}
	if _, err := Analyze(g, Options{}); !errors.Is(err, boom) {
		t.Errorf("err %v, want the second labelling's error", err)
	}
}

func bl(x0, y0, x1, y1 int) blob { return blob{image.Rect(x0, y0, x1, y1)} }

// Every cut a tree needs is counted: with one fewer allowed, the limit is
// reported, whichever branch of the recursion makes the last cut.
func TestXYCutReportsTheLimitFromEveryBranch(t *testing.T) {
	const med = 10
	cases := []struct {
		name   string
		blobs  []blob
		cuts   int
		groups int
	}{
		{"two leaf columns",
			[]blob{bl(0, 0, 50, 70), bl(100, 0, 150, 70)}, 1, 2},
		{"left column has a gap, right is a leaf",
			[]blob{bl(0, 0, 50, 10), bl(0, 60, 50, 70), bl(100, 0, 150, 70)}, 2, 3},
		{"right column has a gap, left is a leaf",
			[]blob{bl(0, 0, 50, 70), bl(100, 0, 150, 10), bl(100, 60, 150, 70)}, 2, 3},
		{"both columns have a gap",
			[]blob{bl(0, 0, 50, 10), bl(0, 50, 50, 60), bl(100, 0, 150, 10), bl(100, 50, 150, 60)}, 3, 4},
		{"top block splits again",
			[]blob{bl(0, 0, 50, 10), bl(0, 40, 50, 50), bl(0, 100, 50, 110)}, 2, 3},
		{"bottom block splits again",
			[]blob{bl(0, 0, 50, 10), bl(0, 60, 50, 70), bl(0, 100, 50, 110)}, 2, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			for limit := 0; limit < c.cuts; limit++ {
				n := 0
				if _, err := xyCut(c.blobs, med, &n, limit); !errors.Is(err, ErrLimit) {
					t.Errorf("limit %d: err %v, want ErrLimit", limit, err)
				}
			}
			n := 0
			got, err := xyCut(c.blobs, med, &n, c.cuts)
			if err != nil {
				t.Fatalf("limit %d: %v", c.cuts, err)
			}
			if len(got) != c.groups || n != c.cuts {
				t.Errorf("%d groups after %d cuts, want %d after %d", len(got), n, c.groups, c.cuts)
			}
		})
	}
}

// A gutter needs four text heights of region: three and a bit is a line with a
// wide space.
func TestGutterNeedsFourTextHeights(t *testing.T) {
	const med = 10
	for _, c := range []struct {
		h      int
		groups int
	}{{4*med - 1, 1}, {4 * med, 2}} {
		n := 0
		got, err := xyCut([]blob{bl(0, 0, 50, c.h), bl(100, 0, 150, c.h)}, med, &n, 10)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != c.groups {
			t.Errorf("region %d tall: %d groups, want %d", c.h, len(got), c.groups)
		}
	}
}

// Rows are ordered by their centre first. Ordered by x alone, the blobs between
// two that share a row would push it out of the three-row look-back.
func TestMergeRowsOrdersByCentreFirst(t *testing.T) {
	rows := mergeRows([]blob{
		bl(0, 0, 10, 10), bl(20, 100, 30, 110), bl(40, 200, 50, 210), bl(60, 300, 70, 310),
		bl(100, 0, 110, 10),
	})
	if len(rows) != 4 {
		t.Fatalf("%d rows, want 4: %v", len(rows), rows)
	}
	if want := image.Rect(0, 0, 110, 10); rows[0] != want {
		t.Errorf("first row %v, want %v", rows[0], want)
	}
}
