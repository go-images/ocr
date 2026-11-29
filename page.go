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
	"unicode"
	"unicode/utf8"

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
	// DefaultMaxCropPixels bounds the crop of one line, margins included: 16
	// megapixels, a line 4096 high and 4096 wide.
	DefaultMaxCropPixels = 1 << 24
)

// maxPad is the largest margin put around a line: a quarter of its height, but
// never more than this. The margin only has to look like paper to the network,
// which sees the line scaled to its own input height.
const maxPad = 64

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
	// It is checked from the planned shape of the line, before the network runs.
	MaxBeamSteps int
	// MaxCropPixels bounds the crop of one line, margins included (zero:
	// DefaultMaxCropPixels). A line over it is [ErrLimit], refused before the
	// crop is allocated.
	MaxCropPixels int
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

// decodeBeam is the decoder, a variable so that a test can fail it: the forward
// pass has refused the same step cap before, so a real output never fails here.
var decodeBeam = (*lstm.Recognizer).DecodeBeam

// Recognize reads a page. ctx is checked before every line (a line is the unit
// of work, at most one network pass), so a deadline stops the page within one
// line's time and returns the context's error.
func Recognize(ctx context.Context, rec *lstm.Recognizer, img image.Image, opt Options) (*Page, error) {
	if rec == nil || img == nil {
		return nil, errors.New("ocr: nil recogniser or image")
	}
	if opt.MaxWords < 0 || opt.MaxColumns < 0 || opt.MaxBeamSteps < 0 || opt.MaxCropPixels < 0 {
		return nil, fmt.Errorf("%w: negative limit", layout.ErrOptions)
	}
	maxWords, maxCols, maxCrop := opt.MaxWords, opt.MaxColumns, int64(opt.MaxCropPixels)
	if maxCrop == 0 {
		maxCrop = DefaultMaxCropPixels
	}
	if maxWords == 0 {
		maxWords = DefaultMaxWords
	}
	if maxCols == 0 {
		maxCols = DefaultMaxColumns
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	lay, err := layout.AnalyzeContext(ctx, img, layout.Options{PSM: opt.PSM, Limits: opt.Layout})
	if err != nil {
		return nil, err
	}
	out := &Page{Bounds: lay.Gray.Bounds(), Angle: lay.Angle}
	height := rec.InputHeight()
	var columns int64
	for li, line := range lay.Lines {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Sizes first, in 64 bits, then the allocation: a line is refused before
		// its crop exists.
		pad, cw, ch, err := cropSize(line.Box, maxCrop)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", li, err)
		}
		columns += scaledColumns(cw, ch, height)
		if columns > int64(maxCols) {
			return nil, fmt.Errorf("%w: lines wider than %d columns in all", ErrLimit, maxCols)
		}
		crop := cropLine(lay.Gray, line.Box, pad)
		o, err := rec.ForwardLineMax(crop, opt.MaxBeamSteps)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", li, err)
		}
		res, err := decodeBeam(rec, o, opt.MaxBeamSteps)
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

// cropSize is the margin and the size of a line's crop, computed in 64 bits
// before anything is allocated: a margin of a quarter of the line's height, at
// least 4 and at most maxPad pixels, on every side. A crop over maxCrop pixels
// is [ErrLimit].
func cropSize(box image.Rectangle, maxCrop int64) (pad, w, h int, err error) {
	pad = min(max(4, box.Dy()/4), maxPad)
	w64, h64 := int64(box.Dx())+2*int64(pad), int64(box.Dy())+2*int64(pad)
	if w64*h64 > maxCrop {
		return 0, 0, 0, fmt.Errorf("%w: a line of %dx%d pixels needs a crop of %d, over %d", ErrLimit, box.Dx(), box.Dy(), w64*h64, maxCrop)
	}
	return pad, int(w64), int(h64), nil
}

// scaledColumns is the width of a w x h crop scaled to the network's input
// height, in 64 bits: the product overflows 32 bits long before the crop does.
func scaledColumns(w, h, height int) int64 {
	return int64(w) * int64(height) / int64(max(h, 1))
}

// cropLine copies the line box onto white, with the margin pad that [cropSize]
// chose: the network was trained on lines with some paper around them. Whatever
// a neighbouring line leaves in the margin is not copied.
func cropLine(g *image.Gray, box image.Rectangle, pad int) *image.Gray {
	w, h := box.Dx()+2*pad, box.Dy()+2*pad
	c := image.NewGray(image.Rect(0, 0, w, h))
	for i := range c.Pix {
		c.Pix[i] = 255
	}
	for y := 0; y < box.Dy(); y++ {
		src := g.Pix[(box.Min.Y+y)*g.Stride+box.Min.X : (box.Min.Y+y)*g.Stride+box.Max.X]
		copy(c.Pix[(pad+y)*c.Stride+pad:], src)
	}
	return c
}

// splitWords cuts a decoded line at its spaces. A character's extent [X0, X1) is
// in time steps; a step is cropW/Steps pixels of the crop.
func splitWords(line *lstm.Line, cropW int, box image.Rectangle, pad int) []Word {
	if line.Steps == 0 {
		return nil
	}
	px := func(step int) int {
		x := box.Min.X - pad + int(int64(step)*int64(cropW)/int64(line.Steps))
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
		text := CleanText(c.Text)
		if text == "" { // nothing printable: a control, a non-character
			continue
		}
		if !open {
			x0, worst, open = c.X0, 0, true
		}
		x1 = c.X1
		worst = min(worst, c.Cert)
		sb.WriteString(text)
	}
	flush()
	return words
}

// CleanText removes from s what must not reach a terminal, a log or an XML
// document from an OCR model's output, whatever the model emitted: invalid
// UTF-8, the control characters (C0, DEL and C1, so NUL and ESC), the line and
// paragraph separators, the bidirectional embedding, override and isolate
// controls, and the Unicode non-characters. Every [Word] text is cleaned.
func CleanText(s string) string {
	var sb strings.Builder
	for i := 0; i < len(s); {
		r, n := utf8.DecodeRuneInString(s[i:])
		if !(r == utf8.RuneError && n == 1) && !unprintable(r) {
			sb.WriteString(s[i : i+n])
		}
		i += n
	}
	return sb.String()
}

func unprintable(r rune) bool {
	switch {
	case unicode.IsControl(r):
	case r == 0x2028 || r == 0x2029: // line and paragraph separators
	case r >= 0x202A && r <= 0x202E: // bidi embeddings and overrides
	case r >= 0x2066 && r <= 0x2069: // bidi isolates
	case r >= 0xFDD0 && r <= 0xFDEF, r&0xFFFE == 0xFFFE: // non-characters
	default:
		return false
	}
	return true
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
