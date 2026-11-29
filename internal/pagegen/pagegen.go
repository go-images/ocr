// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Package pagegen draws synthetic text pages (Go Regular, dark on white) for the
// layout and page tests, so that the expected text and the expected boxes are
// known by construction.
package pagegen

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"

	"golang.org/x/image/font"
	"golang.org/x/image/font/gofont/goregular"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
)

// Text is a block of lines whose first line's top is at (X, Y).
type Text struct {
	X, Y  int
	Lines []string
}

// The two steps that cannot fail on the embedded font, as variables so that a
// test can make each one fail.
var (
	parseFont = opentype.Parse
	newFace   = opentype.NewFace
)

// Box is where one drawn line landed: its text and the ink's bounding box.
type Box struct {
	Text string
	Rect image.Rectangle
}

// Render draws the blocks on a w x h white page with the face at size pixels and
// returns the page and the box of every drawn line, in drawing order.
func Render(w, h int, size float64, blocks []Text) (*image.Gray, []Box, error) {
	if w <= 0 || h <= 0 || size < 4 {
		return nil, nil, errors.New("pagegen: bad size")
	}
	f, err := parseFont(goregular.TTF)
	if err != nil {
		return nil, nil, fmt.Errorf("pagegen: font: %w", err)
	}
	face, err := newFace(f, &opentype.FaceOptions{Size: size, DPI: 72, Hinting: font.HintingFull})
	if err != nil {
		return nil, nil, fmt.Errorf("pagegen: face: %w", err)
	}
	defer face.Close()
	page := image.NewGray(image.Rect(0, 0, w, h))
	draw.Draw(page, page.Rect, image.NewUniform(color.Gray{255}), image.Point{}, draw.Src)
	pitch := int(size * 1.5)
	var boxes []Box
	for _, b := range blocks {
		for i, s := range b.Lines {
			baseline := b.Y + i*pitch + int(size)
			// The line is drawn alone first, so that its box holds its own ink
			// and not a neighbour's descender.
			alone := image.NewGray(page.Rect)
			draw.Draw(alone, alone.Rect, image.NewUniform(color.Gray{255}), image.Point{}, draw.Src)
			d := &font.Drawer{Dst: alone, Src: image.NewUniform(color.Gray{0}), Face: face,
				Dot: fixed.P(b.X, baseline)}
			d.DrawString(s)
			boxes = append(boxes, Box{Text: s, Rect: inkRect(alone, alone.Rect)})
			for j, v := range alone.Pix {
				page.Pix[j] = min(page.Pix[j], v)
			}
		}
	}
	return page, boxes, nil
}

func inkRect(g *image.Gray, r image.Rectangle) image.Rectangle {
	r = r.Intersect(g.Rect)
	out := image.Rectangle{Min: r.Max, Max: r.Min}
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			if g.GrayAt(x, y).Y < 128 {
				out.Min.X, out.Max.X = min(out.Min.X, x), max(out.Max.X, x+1)
				out.Min.Y, out.Max.Y = min(out.Min.Y, y), max(out.Max.Y, y+1)
			}
		}
	}
	return out
}
