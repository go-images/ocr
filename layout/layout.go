// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Package layout finds the text lines of a page: it binarises (Otsu), straightens
// a skewed page, labels the connected components, drops those that cannot be
// text, joins what is left into lines with a run-length smear (RLSA), and orders
// the lines by a recursive X-Y cut, so that a two-column page is read one
// column after the other.
//
// It is deliberately simple: one script direction (left to right, top to
// bottom), no tables, no images-with-captions, no curved lines. A page it cannot
// split into columns reads as one block. It is not a port of Tesseract's
// page-layout analysis.
//
// Every input is bounded: the page size, the component count, the line count
// and the cut depth are limits, and exceeding one is an error ([ErrLimit]),
// never a truncated answer.
package layout

import (
	"errors"
	"fmt"
	"image"
	"image/draw"
	"math"
	"sort"

	"github.com/go-images/images/ops"
)

// Page segmentation modes, with Tesseract's numbers.
const (
	// PSMAuto (3) finds columns and reads them in order.
	PSMAuto = 3
	// PSMBlock (6) takes the page as one uniform block of text: lines, no columns.
	PSMBlock = 6
	// PSMLine (7) takes the whole image as one line.
	PSMLine = 7
)

// Defaults of [Limits].
const (
	DefaultMaxPixels     = 1 << 26 // 64 megapixels
	DefaultMaxComponents = 1 << 18
	DefaultMaxLines      = 1 << 12
	DefaultMaxCuts       = 1 << 10
)

var (
	// ErrLimit is returned when the page exceeds one of the [Limits].
	ErrLimit = errors.New("layout: a limit is exceeded")
	// ErrOptions is returned for an unknown mode or a negative limit.
	ErrOptions = errors.New("layout: bad options")
)

// Limits bound the work. A zero field keeps the default; a negative one is an
// error.
type Limits struct {
	MaxPixels     int // width x height of the page
	MaxComponents int // connected components of the page
	MaxLines      int // lines found
	MaxCuts       int // X-Y cuts made
}

func (l Limits) withDefaults() (Limits, error) {
	if l.MaxPixels < 0 || l.MaxComponents < 0 || l.MaxLines < 0 || l.MaxCuts < 0 {
		return l, fmt.Errorf("%w: negative limit %+v", ErrOptions, l)
	}
	if l.MaxPixels == 0 {
		l.MaxPixels = DefaultMaxPixels
	}
	if l.MaxComponents == 0 {
		l.MaxComponents = DefaultMaxComponents
	}
	if l.MaxLines == 0 {
		l.MaxLines = DefaultMaxLines
	}
	if l.MaxCuts == 0 {
		l.MaxCuts = DefaultMaxCuts
	}
	return l, nil
}

// Options select the mode and the limits.
type Options struct {
	// PSM is PSMAuto (the default, also for 0), PSMBlock or PSMLine.
	PSM int
	// DeskewThreshold is the tilt, in degrees, under which the page is left
	// alone. Zero means 0.3. A negative value disables straightening.
	DeskewThreshold float64
	Limits
}

// Line is one text line: its box in the coordinates of [Page.Gray], and the
// block (column or paragraph group) it belongs to.
type Line struct {
	Box   image.Rectangle
	Block int
}

// Page is the result. Lines are in reading order.
type Page struct {
	// Gray is the page as grey levels, dark text on a light ground (inverted if
	// it was light on dark) and straightened by Angle. Every box refers to it.
	Gray *image.Gray
	// Ink marks the text pixels of Gray (255), after the size filter.
	Ink *image.Gray
	// Angle is the skew that was measured, in degrees (positive: the text ran up
	// to the right); the page was turned back by it unless it was under the
	// threshold.
	Angle float64
	// TextHeight is the median component height, the unit of every distance
	// below.
	TextHeight int
	Lines      []Line
}

// Analyze finds the lines of img.
func Analyze(img image.Image, opt Options) (*Page, error) {
	lim, err := opt.Limits.withDefaults()
	if err != nil {
		return nil, err
	}
	switch opt.PSM {
	case 0, PSMAuto, PSMBlock, PSMLine:
	default:
		return nil, fmt.Errorf("%w: page segmentation mode %d", ErrOptions, opt.PSM)
	}
	if math.IsNaN(opt.DeskewThreshold) {
		return nil, fmt.Errorf("%w: NaN threshold", ErrOptions)
	}
	b := img.Bounds()
	if b.Dx() <= 0 || b.Dy() <= 0 {
		return nil, fmt.Errorf("%w: empty image", ErrOptions)
	}
	if int64(b.Dx())*int64(b.Dy()) > int64(lim.MaxPixels) {
		return nil, fmt.Errorf("%w: %dx%d pixels exceed %d", ErrLimit, b.Dx(), b.Dy(), lim.MaxPixels)
	}
	gray := toGray(img)
	ink := binarise(gray)
	if inkFraction(ink) > 0.5 { // light text on a dark ground
		invert(gray)
		invert(ink)
	}
	page := &Page{Gray: gray, Ink: ink}
	if opt.PSM == PSMLine {
		return singleLine(page, lim)
	}
	if thr := opt.DeskewThreshold; thr >= 0 {
		if thr == 0 {
			thr = 0.3
		}
		page.straighten(thr)
	}
	if err := page.findLines(opt.PSM == PSMBlock, lim); err != nil {
		return nil, err
	}
	return page, nil
}

func singleLine(p *Page, lim Limits) (*Page, error) {
	box := inkBounds(p.Ink, p.Ink.Bounds())
	if box.Empty() {
		return p, nil
	}
	p.TextHeight = box.Dy()
	p.Lines = []Line{{Box: box}}
	return p, nil
}

func toGray(img image.Image) *image.Gray {
	b := img.Bounds()
	g := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	// draw has a fast path for the common types, converts the others through the
	// grey model, and honours a non-zero origin.
	draw.Draw(g, g.Rect, img, b.Min, draw.Src)
	return g
}

// binarise marks the pixels at or under the Otsu threshold.
func binarise(g *image.Gray) *image.Gray {
	t := ops.OtsuThreshold(g)
	m := image.NewGray(g.Rect)
	for i, v := range g.Pix {
		if v <= t {
			m.Pix[i] = 255
		}
	}
	return m
}

func inkFraction(m *image.Gray) float64 {
	n := 0
	for _, v := range m.Pix {
		if v != 0 {
			n++
		}
	}
	return float64(n) / float64(len(m.Pix))
}

func invert(g *image.Gray) {
	for i, v := range g.Pix {
		g.Pix[i] = 255 - v
	}
}

// inkBounds is the bounding box of the ink inside r.
func inkBounds(m *image.Gray, r image.Rectangle) image.Rectangle {
	r = r.Intersect(m.Bounds())
	out := image.Rectangle{Min: r.Max, Max: r.Min}
	for y := r.Min.Y; y < r.Max.Y; y++ {
		row := m.Pix[y*m.Stride+r.Min.X : y*m.Stride+r.Max.X]
		for i, v := range row {
			if v == 0 {
				continue
			}
			x := r.Min.X + i
			out.Min.X, out.Max.X = min(out.Min.X, x), max(out.Max.X, x+1)
			out.Min.Y, out.Max.Y = min(out.Min.Y, y), max(out.Max.Y, y+1)
		}
	}
	if out.Min.X > out.Max.X {
		return image.Rectangle{}
	}
	return out
}

// straighten turns the page back by its measured skew. A blank page, or one
// whose skew is beyond the search range, is left as it is: the lines are then
// found on the page as given.
func (p *Page) straighten(threshold float64) {
	angle, err := ops.SkewAngle(p.Gray, ops.SkewOptions{})
	if err != nil {
		return
	}
	p.Angle = angle
	if math.Abs(angle) < threshold {
		return
	}
	// Rotate fills with zero, so the page is turned inverted (text bright on a
	// dark ground) and the corners come back as paper.
	inv := image.NewGray(p.Gray.Rect)
	for i, v := range p.Gray.Pix {
		inv.Pix[i] = 255 - v
	}
	rot := ops.Rotate(inv, -angle, false)
	g := image.NewGray(p.Gray.Rect)
	for y := 0; y < g.Rect.Dy(); y++ {
		for x := 0; x < g.Rect.Dx(); x++ {
			g.Pix[y*g.Stride+x] = 255 - rot.Pix[y*rot.Stride+4*x]
		}
	}
	p.Gray = g
	p.Ink = binarise(g)
}

// A blob is a line fragment found by the smear.
type blob struct{ box image.Rectangle }

// label is the component labeller, a variable so that a test can fail the
// second pass, which the first one's limit makes unreachable with real input.
var label = ops.ConnectedComponents

// components labels m, a component count over the limit being [ErrLimit].
func components(m *image.Gray, lim Limits) ([]ops.Component, error) {
	comps, err := label(m, ops.ComponentOptions{MaxComponents: lim.MaxComponents})
	if errors.Is(err, ops.ErrComponentLimit) {
		return nil, fmt.Errorf("%w: %v", ErrLimit, err)
	}
	return comps, err
}

func (p *Page) findLines(block bool, lim Limits) error {
	comps, err := components(p.Ink, lim)
	if err != nil {
		return err
	}
	// Median height of the components that are not specks.
	var hs []int
	for _, c := range comps {
		if c.Area >= minArea {
			hs = append(hs, c.Bounds.Dy())
		}
	}
	if len(hs) == 0 {
		return nil
	}
	sort.Ints(hs)
	med := max(hs[len(hs)/2], 2)
	p.TextHeight = med
	// Erase what cannot be text: specks, rules, frames and pictures.
	for _, c := range comps {
		if !isText(c, med) {
			erase(p.Ink, c)
		}
	}
	smear := smeared(p.Ink, int(math.Ceil(1.5*float64(med))))
	blobs, err := components(smear, lim)
	if err != nil {
		return err
	}
	var bs []blob
	for _, c := range blobs {
		if c.Bounds.Dy() >= med/2 && c.Bounds.Dx() >= med/2 {
			bs = append(bs, blob{c.Bounds})
		}
	}
	cuts := 0
	var groups [][]blob
	if block {
		groups = [][]blob{bs}
	} else if groups, err = xyCut(bs, med, &cuts, lim.MaxCuts); err != nil {
		return err
	}
	for i, g := range groups {
		for _, box := range mergeRows(g) {
			if len(p.Lines) >= lim.MaxLines {
				return fmt.Errorf("%w: more than %d lines", ErrLimit, lim.MaxLines)
			}
			p.Lines = append(p.Lines, Line{Box: box, Block: i})
		}
	}
	return nil
}

const minArea = 3

// isText keeps the components whose size is that of a letter or a word.
func isText(c ops.Component, med int) bool {
	w, h := c.Bounds.Dx(), c.Bounds.Dy()
	switch {
	case c.Area < minArea:
		return false
	case h > 8*med: // a vertical rule, a frame, a picture
		return false
	case w > 30*med: // a horizontal rule
		return false
	case h*3 <= med && w > 6*med: // a thin line
		return false
	}
	return true
}

// erase clears one component from the mask. It starts from an ink pixel of the
// component's top row, which no other component can own inside its box when the
// component is a frame or a rule, and floods in 8-connectivity; the cost is the
// component's area.
func erase(m *image.Gray, c ops.Component) {
	y := c.Bounds.Min.Y
	for x := c.Bounds.Min.X; x < c.Bounds.Max.X; x++ {
		if m.Pix[y*m.Stride+x] != 0 {
			flood(m, x, y)
			return
		}
	}
}

func flood(m *image.Gray, x0, y0 int) {
	w, h := m.Rect.Dx(), m.Rect.Dy()
	stack := []int{y0*w + x0}
	m.Pix[y0*m.Stride+x0] = 0
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		x, y := i%w, i/w
		for dy := -1; dy <= 1; dy++ {
			for dx := -1; dx <= 1; dx++ {
				nx, ny := x+dx, y+dy
				if nx < 0 || ny < 0 || nx >= w || ny >= h || m.Pix[ny*m.Stride+nx] == 0 {
					continue
				}
				m.Pix[ny*m.Stride+nx] = 0
				stack = append(stack, ny*w+nx)
			}
		}
	}
}

// smeared is the horizontal run-length smoothing: a gap of at most gap blank
// pixels between two ink pixels of a row is filled.
func smeared(m *image.Gray, gap int) *image.Gray {
	out := image.NewGray(m.Rect)
	w, h := m.Rect.Dx(), m.Rect.Dy()
	for y := 0; y < h; y++ {
		row := m.Pix[y*m.Stride : y*m.Stride+w]
		o := out.Pix[y*out.Stride : y*out.Stride+w]
		last := -1 // the last ink pixel seen
		for x, v := range row {
			if v == 0 {
				continue
			}
			if last >= 0 && x-last-1 <= gap {
				for k := last; k <= x; k++ {
					o[k] = 255
				}
			}
			o[x] = 255
			last = x
		}
	}
	return out
}

// xyCut orders the blobs: it cuts at the widest vertical gutter (at least
// 3 text heights, and only through a region tall enough to hold columns), or
// else at the first horizontal gap of at least 2 text heights, and recurses.
// The groups come back in reading order.
func xyCut(bs []blob, med int, cuts *int, maxCuts int) ([][]blob, error) {
	if len(bs) == 0 {
		return nil, nil
	}
	// The bound is checked when a cut is about to be made, not on entry: a leaf
	// makes none.
	cut := func() error {
		if *cuts >= maxCuts {
			return fmt.Errorf("%w: more than %d cuts", ErrLimit, maxCuts)
		}
		*cuts++
		return nil
	}
	if a, b, ok := cutAt(bs, med, true); ok {
		if err := cut(); err != nil {
			return nil, err
		}
		left, err := xyCut(a, med, cuts, maxCuts)
		if err != nil {
			return nil, err
		}
		right, err := xyCut(b, med, cuts, maxCuts)
		if err != nil {
			return nil, err
		}
		return append(left, right...), nil
	}
	if a, b, ok := cutAt(bs, med, false); ok {
		if err := cut(); err != nil {
			return nil, err
		}
		top, err := xyCut(a, med, cuts, maxCuts)
		if err != nil {
			return nil, err
		}
		bottom, err := xyCut(b, med, cuts, maxCuts)
		if err != nil {
			return nil, err
		}
		return append(top, bottom...), nil
	}
	return [][]blob{bs}, nil
}

// cutAt splits the blobs at a gap of their projection on the x axis
// (vertical true) or the y axis.
func cutAt(bs []blob, med int, vertical bool) (lo, hi []blob, ok bool) {
	span := func(b blob) (int, int) {
		if vertical {
			return b.box.Min.X, b.box.Max.X
		}
		return b.box.Min.Y, b.box.Max.Y
	}
	sorted := append([]blob(nil), bs...)
	sort.Slice(sorted, func(i, j int) bool {
		a, _ := span(sorted[i])
		b, _ := span(sorted[j])
		return a < b
	})
	if vertical {
		// A gutter needs lines to separate: a region of one or two text rows is
		// a line with wide spaces.
		top, bottom := sorted[0].box.Min.Y, sorted[0].box.Max.Y
		for _, b := range sorted {
			top, bottom = min(top, b.box.Min.Y), max(bottom, b.box.Max.Y)
		}
		if bottom-top < 4*med {
			return nil, nil, false
		}
	}
	need := 2 * med
	if vertical {
		need = 3 * med
	}
	best, bestGap, edge := -1, 0, 0
	_, edge = span(sorted[0])
	for i := 1; i < len(sorted); i++ {
		a, b := span(sorted[i])
		if gap := a - edge; gap >= need && gap > bestGap {
			best, bestGap = i, gap
		}
		edge = max(edge, b)
	}
	if best < 0 {
		return nil, nil, false
	}
	return sorted[:best], sorted[best:], true
}

// mergeRows joins the blobs of one group that share a text row and returns
// their boxes from top to bottom.
func mergeRows(bs []blob) []image.Rectangle {
	sorted := append([]blob(nil), bs...)
	sort.Slice(sorted, func(i, j int) bool {
		ci := sorted[i].box.Min.Y + sorted[i].box.Max.Y
		cj := sorted[j].box.Min.Y + sorted[j].box.Max.Y
		if ci != cj {
			return ci < cj
		}
		return sorted[i].box.Min.X < sorted[j].box.Min.X
	})
	var rows []image.Rectangle
	for _, b := range sorted {
		merged := false
		for i := len(rows) - 1; i >= 0 && i >= len(rows)-3; i-- {
			r := rows[i]
			ov := min(r.Max.Y, b.box.Max.Y) - max(r.Min.Y, b.box.Min.Y)
			if ov*2 >= min(r.Dy(), b.box.Dy()) {
				rows[i] = r.Union(b.box)
				merged = true
				break
			}
		}
		if !merged {
			rows = append(rows, b.box)
		}
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].Min.Y != rows[j].Min.Y {
			return rows[i].Min.Y < rows[j].Min.Y
		}
		return rows[i].Min.X < rows[j].Min.X
	})
	return rows
}
