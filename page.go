// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Package ocr reads the text of a page image in pure Go: a page goes in, words
// with boxes come out. The lines are found by package layout and read by the
// LSTM of package lstm (a Tesseract "fast" or "best" model, beam search decoded,
// no dictionary).
//
// It reads left-to-right, top-to-bottom text on pages of one or two columns. It
// does not do tables, mixed scripts, vertical text or a dictionary.
package ocr

import (
	"context"
	"errors"
	"fmt"
	"image"
	"strings"

	"github.com/go-images/ocr/layout"
	"github.com/go-images/ocr/lstm"
)

// Page segmentation modes, with Tesseract's numbers.
const (
	PSMAuto  = layout.PSMAuto  // 3: columns, read in order (the default)
	PSMBlock = layout.PSMBlock // 6: one uniform block of text
	PSMLine  = layout.PSMLine  // 7: the image is one line
)

// Defaults of [Limits].
const (
	DefaultMaxWords   = 1 << 17
	DefaultMaxColumns = 1 << 20 // scaled line columns over the whole page
)

// ErrLimit is returned when a page exceeds a limit (also layout.ErrLimit).
var ErrLimit = layout.ErrLimit

// Limits bound the work done for one page. A zero field keeps its default.
type Limits struct {
	Layout layout.Limits
	// MaxWords bounds the words returned.
	MaxWords int
	// MaxColumns bounds the sum, over the lines, of the width of the line scaled
	// to the network's input height: the network's cost is proportional to it.
	MaxColumns int
	// MaxBeamSteps bounds the time steps of one line (zero: lstm.DefaultMaxBeamSteps).
	MaxBeamSteps int
}

// Options select the page segmentation mode and the limits.
type Options struct {
	PSM int
	Limits
}

// Word is one recognised word.
type Word struct {
	Text string
	// Box is in the coordinates of the page after straightening (see Page.Angle).
	Box image.Rectangle
	// Baseline is the y of the line's baseline, in the same coordinates.
	Baseline int
	// Conf is the confidence, 0 to 100: 100 + 5 x the lowest character
	// certainty of the word (a certainty is at most 0), clipped.
	Conf int
	// Block and Line number the column or block and the line of the page, from 0
	// in reading order.
	Block, Line int
}

// Page is a recognised page.
type Page struct {
	// Bounds is the page the boxes refer to.
	Bounds image.Rectangle
	// Angle is the measured skew in degrees; the page was turned back by it when
	// it was over the threshold, and the boxes are in the turned page.
	Angle float64
	Words []Word
}

// RecognizePage reads the words of img, in reading order. See [Recognize].
func RecognizePage(ctx context.Context, rec *lstm.Recognizer, img image.Image, opt Options) ([]Word, error) {
	p, err := Recognize(ctx, rec, img, opt)
	if err != nil {
		return nil, err
	}
	return p.Words, nil
}

// Recognize reads a page. ctx is checked before every line (a line is the unit
// of work, at most one network pass), so a deadline stops the page within one
// line's time and returns the context's error.
func Recognize(ctx context.Context, rec *lstm.Recognizer, img image.Image, opt Options) (*Page, error) {
	if rec == nil || img == nil {
		return nil, errors.New("ocr: nil recogniser or image")
	}
	if opt.MaxWords < 0 || opt.MaxColumns < 0 || opt.MaxBeamSteps < 0 {
		return nil, fmt.Errorf("%w: negative limit", layout.ErrOptions)
	}
	maxWords, maxCols := opt.MaxWords, opt.MaxColumns
	if maxWords == 0 {
		maxWords = DefaultMaxWords
	}
	if maxCols == 0 {
		maxCols = DefaultMaxColumns
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	lay, err := layout.Analyze(img, layout.Options{PSM: opt.PSM, Limits: opt.Layout})
	if err != nil {
		return nil, err
	}
	out := &Page{Bounds: lay.Gray.Bounds(), Angle: lay.Angle}
	height := rec.InputHeight()
	columns := 0
	for li, line := range lay.Lines {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		crop, pad := cropLine(lay.Gray, line.Box)
		columns += crop.Bounds().Dx() * height / max(crop.Bounds().Dy(), 1)
		if columns > maxCols {
			return nil, fmt.Errorf("%w: lines wider than %d columns in all", ErrLimit, maxCols)
		}
		o, err := rec.ForwardLine(crop)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", li, err)
		}
		res, err := rec.DecodeBeam(o, opt.MaxBeamSteps)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", li, err)
		}
		base := baseline(lay.Ink, line.Box)
		for _, w := range splitWords(res, crop.Bounds().Dx(), line.Box, pad) {
			if len(out.Words) >= maxWords {
				return nil, fmt.Errorf("%w: more than %d words", ErrLimit, maxWords)
			}
			w.Box = tighten(lay.Ink, w.Box)
			w.Baseline, w.Block, w.Line = base, line.Block, li
			out.Words = append(out.Words, w)
		}
	}
	return out, nil
}

// cropLine copies the line box onto white, with a margin of a quarter of the
// line's height (at least 4 pixels) on every side: the network was trained on
// lines with some paper around them. Whatever a neighbouring line leaves in the
// margin is not copied.
func cropLine(g *image.Gray, box image.Rectangle) (*image.Gray, int) {
	pad := max(4, box.Dy()/4)
	w, h := box.Dx()+2*pad, box.Dy()+2*pad
	c := image.NewGray(image.Rect(0, 0, w, h))
	for i := range c.Pix {
		c.Pix[i] = 255
	}
	for y := 0; y < box.Dy(); y++ {
		src := g.Pix[(box.Min.Y+y)*g.Stride+box.Min.X : (box.Min.Y+y)*g.Stride+box.Max.X]
		copy(c.Pix[(pad+y)*c.Stride+pad:], src)
	}
	return c, pad
}

// splitWords cuts a decoded line at its spaces. A character's extent [X0, X1) is
// in time steps; a step is cropW/Steps pixels of the crop.
func splitWords(line *lstm.Line, cropW int, box image.Rectangle, pad int) []Word {
	if line.Steps == 0 {
		return nil
	}
	px := func(step int) int {
		x := box.Min.X - pad + step*cropW/line.Steps
		return min(max(x, box.Min.X), box.Max.X)
	}
	var words []Word
	var sb strings.Builder
	x0, x1, worst := 0, 0, float32(0)
	open := false
	flush := func() {
		if open && sb.Len() > 0 {
			// At least one pixel wide, and inside the line's box.
			l := min(px(x0), box.Max.X-1)
			words = append(words, Word{
				Text: sb.String(),
				Box:  image.Rect(l, box.Min.Y, min(max(px(x1), l+1), box.Max.X), box.Max.Y),
				Conf: confidence(worst),
			})
		}
		sb.Reset()
		open = false
	}
	for _, c := range line.Chars {
		if c.Text == "" {
			continue
		}
		if strings.TrimSpace(c.Text) == "" {
			flush()
			continue
		}
		if !open {
			x0, worst, open = c.X0, 0, true
		}
		x1 = c.X1
		worst = min(worst, c.Cert)
		sb.WriteString(c.Text)
	}
	flush()
	return words
}

func confidence(cert float32) int {
	return int(min(max(100+5*cert, 0), 100))
}

// tighten shrinks a word's box vertically to the ink inside it.
func tighten(ink *image.Gray, box image.Rectangle) image.Rectangle {
	box = box.Intersect(ink.Bounds())
	top, bottom := box.Max.Y, box.Min.Y
	for y := box.Min.Y; y < box.Max.Y; y++ {
		row := ink.Pix[y*ink.Stride+box.Min.X : y*ink.Stride+box.Max.X]
		for _, v := range row {
			if v != 0 {
				top, bottom = min(top, y), max(bottom, y+1)
				break
			}
		}
	}
	if top >= bottom {
		return box
	}
	box.Min.Y, box.Max.Y = top, bottom
	return box
}

// baseline is the y of the line's baseline: the row, in the lower part of the
// box, under which the ink thins out the most, because the descenders are all
// that is left there.
func baseline(ink *image.Gray, box image.Rectangle) int {
	n := box.Dy()
	count := make([]int, n+1)
	for y := 0; y < n; y++ {
		row := ink.Pix[(box.Min.Y+y)*ink.Stride+box.Min.X : (box.Min.Y+y)*ink.Stride+box.Max.X]
		for _, v := range row {
			if v != 0 {
				count[y]++
			}
		}
	}
	best, bestDrop := n, 0
	for y := n / 3; y < n; y++ {
		if drop := count[y] - count[y+1]; drop > bestDrop {
			best, bestDrop = y+1, drop
		}
	}
	return box.Min.Y + best
}
