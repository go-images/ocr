// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package pagegen

import (
	"errors"
	"image"
	"strings"
	"testing"

	"golang.org/x/image/font"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/font/sfnt"
)

func TestSet(t *testing.T) {
	docs, err := Set()
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 5 {
		t.Fatalf("%d pages", len(docs))
	}
	for _, d := range docs {
		dark := 0
		for _, v := range d.Image.Pix {
			if v < 128 {
				dark++
			}
		}
		if dark == 0 || strings.Count(d.Truth, "\n") < 4 {
			t.Errorf("%s: %d dark pixels, truth %q", d.Name, dark, d.Truth)
		}
	}
}

func TestTiltKeepsPaperWhite(t *testing.T) {
	docs, _ := Set()
	g := docs[0].Image
	tilted := Tilt(g, 3)
	if tilted.Bounds() != g.Bounds() {
		t.Fatalf("bounds %v", tilted.Bounds())
	}
	if tilted.Pix[0] != 255 || tilted.Pix[len(tilted.Pix)-1] != 255 {
		t.Error("corners are not paper")
	}
	same := true
	for i := range g.Pix {
		if g.Pix[i] != tilted.Pix[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("tilt changed nothing")
	}
}

func TestSetNamesTheFailingPage(t *testing.T) {
	defer func(r func(int, int, float64, []Text) (*image.Gray, []Box, error)) { render = r }(render)
	boom := errors.New("boom")
	want := []string{"prose1", "invoice1", "paragraphs", "columns2", "skew2"}
	for n, name := range want {
		calls := 0
		render = func(w, h int, size float64, b []Text) (*image.Gray, []Box, error) {
			calls++
			if calls == n+1 {
				return nil, nil, boom
			}
			return Render(w, h, size, b)
		}
		if _, err := Set(); !errors.Is(err, boom) || !strings.Contains(err.Error(), name+": boom") {
			t.Errorf("call %d: %v, want %s", n+1, err, name)
		}
	}
}

func TestRenderRefusals(t *testing.T) {
	for _, c := range []struct {
		w, h int
		size float64
	}{{0, 10, 20}, {10, 0, 20}, {10, 10, 3}, {-1, 10, 20}} {
		if _, _, err := Render(c.w, c.h, c.size, nil); err == nil || !strings.Contains(err.Error(), "bad size") {
			t.Errorf("%+v: %v", c, err)
		}
	}
	boom := errors.New("boom")
	defer func(p func([]byte) (*sfnt.Font, error), f func(*sfnt.Font, *opentype.FaceOptions) (font.Face, error)) {
		parseFont, newFace = p, f
	}(parseFont, newFace)
	parseFont = func([]byte) (*sfnt.Font, error) { return nil, boom }
	if _, _, err := Render(10, 10, 20, nil); !errors.Is(err, boom) || !strings.Contains(err.Error(), "font") {
		t.Errorf("font: %v", err)
	}
	parseFont = opentype.Parse
	newFace = func(*sfnt.Font, *opentype.FaceOptions) (font.Face, error) { return nil, boom }
	if _, _, err := Render(10, 10, 20, nil); !errors.Is(err, boom) || !strings.Contains(err.Error(), "face") {
		t.Errorf("face: %v", err)
	}
}
