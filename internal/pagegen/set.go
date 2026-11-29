// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package pagegen

import (
	"fmt"
	"image"
	"strings"

	"github.com/go-images/images/ops"
)

// Doc is a synthetic page with the text it holds, in reading order, one line
// per drawn line.
type Doc struct {
	Name  string
	Image *image.Gray
	Truth string
}

var prose = []string{
	"It was the best of times, it was the worst of times,",
	"it was the age of wisdom, it was the age of foolishness,",
	"it was the epoch of belief, it was the epoch of incredulity,",
	"it was the season of Light, it was the season of Darkness,",
	"it was the spring of hope, it was the winter of despair,",
	"we had everything before us, we had nothing before us,",
	"we were all going direct to Heaven, we were all going",
	"direct the other way; in short, the period was so far like",
}

var invoice = []string{
	"Invoice No. 2024-0017 due 30/11/2026",
	"Customer: Alice Martin, 12 rue de la Paix, 75002 Paris",
	"Item 1: 3 x widgets at 14.50 EUR = 43.50 EUR",
	"Item 2: 12 x bolts (M8) at 0.35 EUR = 4.20 EUR",
	"Subtotal 47.70 EUR, VAT 20% 9.54 EUR, total 57.24 EUR",
	"Payment by bank transfer within 30 days, thank you.",
}

// render is Render, as a variable so that a test can fail one page.
var render = Render

func join(lines []string) string { return strings.Join(lines, "\n") }

// Set returns the pages of the end-to-end comparison.
func Set() ([]Doc, error) {
	var docs []Doc
	add := func(name string, w, h int, size float64, blocks []Text, truth []string) error {
		g, _, err := render(w, h, size, blocks)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		docs = append(docs, Doc{Name: name, Image: g, Truth: join(truth)})
		return nil
	}
	if err := add("prose1", 1000, 620, 30, []Text{{X: 50, Y: 40, Lines: prose}}, prose); err != nil {
		return nil, err
	}
	if err := add("invoice1", 1000, 420, 30, []Text{{X: 50, Y: 40, Lines: invoice}}, invoice); err != nil {
		return nil, err
	}
	if err := add("paragraphs", 1000, 760, 28,
		[]Text{{X: 50, Y: 40, Lines: prose[:4]}, {X: 50, Y: 330, Lines: prose[4:]}}, prose); err != nil {
		return nil, err
	}
	left, right := prose[:4], prose[4:]
	title := "Two columns on one page"
	if err := add("columns2", 1900, 520, 24, []Text{
		{X: 40, Y: 30, Lines: []string{title}},
		{X: 40, Y: 120, Lines: left}, {X: 1000, Y: 120, Lines: right},
	}, append(append([]string{title}, left...), right...)); err != nil {
		return nil, err
	}
	g, _, err := render(1000, 620, 30, []Text{{X: 50, Y: 40, Lines: prose}})
	if err != nil {
		return nil, fmt.Errorf("skew2: %w", err)
	}
	docs = append(docs, Doc{Name: "skew2", Image: Tilt(g, 1.5), Truth: join(prose)})
	return docs, nil
}

// Tilt turns a dark-on-white page by deg degrees counter-clockwise, the corners
// coming back white.
func Tilt(g *image.Gray, deg float64) *image.Gray {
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
