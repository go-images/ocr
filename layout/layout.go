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
	"context"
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

// Defaults of [Limits]. DefaultMaxPixels is in its own build-tagged files: 64
// megapixels, but 16 on js/wasm, where a module's linear memory is far smaller
// than a process's.
const (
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
	// threshold, or turning it would have lost ink. It is 0 for a page with too
	// little ink to measure a skew on (a few hundred pixels, a line's height).
	Angle float64
	// TextHeight is the median component height, the unit of every distance
	// below.
	TextHeight int
	Lines      []Line
}

// Analyze finds the lines of img. It is [AnalyzeContext] with a context that is
// never done.
func Analyze(img image.Image, opt Options) (*Page, error) {
	return AnalyzeContext(context.Background(), img, opt)
}

// AnalyzeContext finds the lines of img, giving up with ctx's error between its
// stages, at every X-Y cut and for every group of lines.
//
// Memory: the page is held as grey levels, as its ink mask and as the smeared
// mask (one byte per pixel each), plus the labelling tables of at most
// MaxComponents components (see ops.ConnectedComponents); a skewed page is
// turned in grey, one byte per pixel again. The Otsu level is read from the grey
// page in place. Measured on a tilted page at the 64 megapixel cap: 2.77 bytes
// per pixel, 177 MiB; a caller with less lowers MaxPixels.
func AnalyzeContext(ctx context.Context, img image.Image, opt Options) (*Page, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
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
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	if err := page.findLines(ctx, opt.PSM == PSMBlock, lim); err != nil {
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
	t := ops.OtsuThresholdGray(g) // read in place: no RGBA copy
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
	if !p.skewEvidence() {
		return
	}
	// The skew is measured on a copy reduced to the search's own budget, by an
	// integer box filter in grey: SkewAngle would otherwise convert the whole page
	// to RGBA first, four bytes per pixel, to reduce it afterwards.
	angle, err := ops.SkewAngle(shrinkGray(p.Gray, skewBudget), ops.SkewOptions{MaxPixels: skewBudget})
	if err != nil {
		return
	}
	p.Angle = angle
	if math.Abs(angle) < threshold {
		return
	}
	p.turnKeepingInk(angle)
}

// Evidence of a skew: the search returns an extreme angle for a page it has
// nothing to measure on (one pixel wide, a few specks), so below these it is not
// run. A text line is at least minSkewHeight high and carries far more than
// minSkewInk ink pixels.
const (
	minSkewInk    = 256
	minSkewHeight = 8
	minSkewWidth  = 16
)

// skewEvidence reports whether the ink is enough to measure a skew on.
func (p *Page) skewEvidence() bool {
	n := inkPixels(p.Ink)
	if n < minSkewInk {
		return false
	}
	box := inkBounds(p.Ink, p.Ink.Bounds())
	return box.Dx() >= minSkewWidth && box.Dy() >= minSkewHeight
}

// inkPixels counts the marked pixels of m.
func inkPixels(m *image.Gray) int {
	n := 0
	for _, v := range m.Pix {
		if v != 0 {
			n++
		}
	}
	return n
}

// turnKeepingInk turns the page back by angle, unless that loses more than a
// tenth of the ink (it leaves the canvas, as a rotation about the centre does
// for ink in a corner): the page is then kept as it is.
func (p *Page) turnKeepingInk(angle float64) {
	before := inkPixels(p.Ink)
	// The ink mask is rebuilt from the turned page, so it is not kept meanwhile;
	// the turn is made in grey, one byte per pixel in and out, with white corners.
	p.Ink = nil
	rot := ops.RotateGray(p.Gray, -angle, 255)
	ink := binarise(rot)
	if inkPixels(ink)*10 < before*9 {
		p.Ink = binarise(p.Gray)
		return
	}
	p.Gray, p.Ink = rot, ink
}

// skewBudget is the pixel count of the page the skew is measured on (the default
// of ops.SkewOptions).
const skewBudget = 2_000_000

// shrinkGray reduces g by the smallest integer factor that brings it to at most
// budget pixels, each output pixel the mean of a factor x factor block. A page
// already inside the budget, or one too thin to reduce, is returned as it is.
func shrinkGray(g *image.Gray, budget int) *image.Gray {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	f := 1
	for int64(w/f)*int64(h/f) > int64(budget) {
		f++
	}
	if f == 1 || w/f == 0 || h/f == 0 {
		return g
	}
	ow, oh := w/f, h/f
	out := image.NewGray(image.Rect(0, 0, ow, oh))
	for y := 0; y < oh; y++ {
		o := out.Pix[y*out.Stride : y*out.Stride+ow]
		for x := range o {
			sum := 0
			for dy := 0; dy < f; dy++ {
				row := g.Pix[(y*f+dy)*g.Stride+x*f : (y*f+dy)*g.Stride+x*f+f]
				for _, v := range row {
					sum += int(v)
				}
			}
			o[x] = uint8(sum / (f * f))
		}
	}
	return out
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

func (p *Page) findLines(ctx context.Context, block bool, lim Limits) error {
	comps, err := components(p.Ink, lim)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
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
	if err := ctx.Err(); err != nil {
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
	} else if groups, err = xyCutContext(ctx, bs, med, &cuts, lim.MaxCuts); err != nil {
		return err
	}
	for i, g := range groups {
		if err := ctx.Err(); err != nil {
			return err
		}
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

// erase clears one component from the mask. It floods in 8-connectivity from
// the component's own seed pixel ([ops.Component.Seed]): a pixel of its bounding
// box need not belong to it (a letter can sit inside the box of a diagonal rule),
// so a corner or a top-row pixel could start the fill in another component. A
// seed that is not ink (a mask that is not the one that was labelled) erases
// nothing.
//
// The fill works on runs: a run of ink is cleared as soon as it is found and
// pushed once, so the stack holds at most one entry per run, never one per
// pixel, and the cost is the component's area.
func erase(m *image.Gray, c ops.Component) {
	w, h := m.Rect.Dx(), m.Rect.Dy()
	x0, y0 := c.Seed.X-m.Rect.Min.X, c.Seed.Y-m.Rect.Min.Y
	if x0 < 0 || y0 < 0 || x0 >= w || y0 >= h || m.Pix[y0*m.Stride+x0] == 0 {
		return
	}
	type run struct{ l, r, y int }
	// clearRun zeroes the run of ink through x on row y and returns its extent.
	clearRun := func(x, y int) run {
		row := m.Pix[y*m.Stride : y*m.Stride+w]
		l, r := x, x
		for l > 0 && row[l-1] != 0 {
			l--
		}
		for r+1 < w && row[r+1] != 0 {
			r++
		}
		clear(row[l : r+1])
		return run{l, r, y}
	}
	stack := []run{clearRun(x0, y0)}
	for len(stack) > 0 {
		s := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, y := range [2]int{s.y - 1, s.y + 1} {
			if y < 0 || y >= h {
				continue
			}
			row := m.Pix[y*m.Stride : y*m.Stride+w]
			for x := max(s.l-1, 0); x <= min(s.r+1, w-1); x++ {
				if row[x] != 0 {
					n := clearRun(x, y)
					stack = append(stack, n)
					x = n.r
				}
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
	return xyCutContext(context.Background(), bs, med, cuts, maxCuts)
}

// cutter holds what the recursion shares: the blobs, the scratch the stable
// partition needs, and the mark of which side of the cut a blob went to.
type cutter struct {
	ctx     context.Context
	bs      []blob
	med     int
	cuts    *int
	maxCuts int
	side    []uint8
	scratch []int32
	out     [][]blob
}

// xyCutContext is xyCut, giving up when ctx is done. The blobs are ordered once
// by x and once by y; a cut slices the ordering along its axis and partitions the
// other one stably, so a cut costs O(n) and the whole cut tree O(cuts x n), where
// sorting afresh at every cut made it O(cuts x n log n).
func xyCutContext(ctx context.Context, bs []blob, med int, cuts *int, maxCuts int) ([][]blob, error) {
	if len(bs) == 0 {
		return nil, nil
	}
	byX := make([]int32, len(bs))
	for i := range byX {
		byX[i] = int32(i)
	}
	byY := append([]int32(nil), byX...)
	sort.SliceStable(byX, func(i, j int) bool { return bs[byX[i]].box.Min.X < bs[byX[j]].box.Min.X })
	sort.SliceStable(byY, func(i, j int) bool { return bs[byY[i]].box.Min.Y < bs[byY[j]].box.Min.Y })
	c := &cutter{ctx: ctx, bs: bs, med: med, cuts: cuts, maxCuts: maxCuts,
		side: make([]uint8, len(bs)), scratch: make([]int32, len(bs))}
	if err := c.cut(byX, byY); err != nil {
		return nil, err
	}
	return c.out, nil
}

// cut orders the region whose blobs are byX (by Min.X) and byY (by Min.Y).
func (c *cutter) cut(byX, byY []int32) error {
	if err := c.ctx.Err(); err != nil {
		return err
	}
	// The bound is checked when a cut is about to be made, not on entry: a leaf
	// makes none.
	count := func() error {
		if *c.cuts >= c.maxCuts {
			return fmt.Errorf("%w: more than %d cuts", ErrLimit, c.maxCuts)
		}
		*c.cuts++
		return nil
	}
	if at, ok := c.cutAt(byX, byY, true); ok {
		if err := count(); err != nil {
			return err
		}
		loX, hiX, loY, hiY := c.split(byX, byY, at)
		if err := c.cut(loX, loY); err != nil {
			return err
		}
		return c.cut(hiX, hiY)
	}
	if at, ok := c.cutAt(byX, byY, false); ok {
		if err := count(); err != nil {
			return err
		}
		loY, hiY, loX, hiX := c.split(byY, byX, at)
		if err := c.cut(loX, loY); err != nil {
			return err
		}
		return c.cut(hiX, hiY)
	}
	g := make([]blob, len(byX))
	for i, id := range byX {
		g[i] = c.bs[id]
	}
	c.out = append(c.out, g)
	return nil
}

// split cuts the ordering main before at, and partitions the other ordering,
// keeping its order, into the blobs of each side. The halves of other are slices
// of other itself, so they are disjoint and the recursion may rearrange each.
func (c *cutter) split(main, other []int32, at int) (mLo, mHi, oLo, oHi []int32) {
	for i, id := range main {
		if i < at {
			c.side[id] = 0
		} else {
			c.side[id] = 1
		}
	}
	n, hi := 0, 0
	for _, id := range other {
		if c.side[id] == 0 {
			other[n] = id
			n++
		} else {
			c.scratch[hi] = id
			hi++
		}
	}
	copy(other[n:], c.scratch[:hi])
	return main[:at], main[at:], other[:n], other[n:]
}

// cutAt finds the widest gap of the projection of the region on the x axis
// (vertical true) or the y axis, and returns the index in the ordering of the
// first blob after it. main is the ordering along the axis, other the one along
// the other axis.
func (c *cutter) cutAt(byX, byY []int32, vertical bool) (at int, ok bool) {
	main := byY
	if vertical {
		main = byX
	}
	span := func(id int32) (int, int) {
		b := c.bs[id].box
		if vertical {
			return b.Min.X, b.Max.X
		}
		return b.Min.Y, b.Max.Y
	}
	if vertical {
		// A gutter needs lines to separate: a region of one or two text rows is
		// a line with wide spaces.
		top, bottom := c.bs[byY[0]].box.Min.Y, c.bs[byY[0]].box.Max.Y
		for _, id := range byY {
			b := c.bs[id].box
			top, bottom = min(top, b.Min.Y), max(bottom, b.Max.Y)
		}
		if bottom-top < 4*c.med {
			return 0, false
		}
	}
	need := 2 * c.med
	if vertical {
		need = 3 * c.med
	}
	best, bestGap := -1, 0
	_, edge := span(main[0])
	for i := 1; i < len(main); i++ {
		a, b := span(main[i])
		if gap := a - edge; gap >= need && gap > bestGap {
			best, bestGap = i, gap
		}
		edge = max(edge, b)
	}
	if best < 0 {
		return 0, false
	}
	return best, true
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
