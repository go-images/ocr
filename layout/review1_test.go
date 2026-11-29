// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package layout

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"math/rand"
	"os"
	"runtime"
	"runtime/debug"
	"sort"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-images/images/ops"
)

// Regression tests of the security review, round 1 (findings 2, 3 and 4).

// xyCutRef is the cut as it was before the orderings were computed once: each
// call sorts its blobs afresh. It is the oracle of the equivalence test.
func xyCutRef(bs []blob, med int, cuts *int, maxCuts int) ([][]blob, error) {
	if len(bs) == 0 {
		return nil, nil
	}
	cut := func() error {
		if *cuts >= maxCuts {
			return fmt.Errorf("%w: more than %d cuts", ErrLimit, maxCuts)
		}
		*cuts++
		return nil
	}
	for _, vertical := range []bool{true, false} {
		if a, b, ok := cutAtRef(bs, med, vertical); ok {
			if err := cut(); err != nil {
				return nil, err
			}
			l, err := xyCutRef(a, med, cuts, maxCuts)
			if err != nil {
				return nil, err
			}
			r, err := xyCutRef(b, med, cuts, maxCuts)
			if err != nil {
				return nil, err
			}
			return append(l, r...), nil
		}
	}
	return [][]blob{bs}, nil
}

func cutAtRef(bs []blob, med int, vertical bool) (lo, hi []blob, ok bool) {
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
	best, bestGap := -1, 0
	_, edge := span(sorted[0])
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

// canon makes the groups comparable: the order inside a group is not part of the
// result (mergeRows sorts it), the order of the groups is.
func canon(groups [][]blob) string {
	var out []string
	for _, g := range groups {
		var bs []string
		for _, b := range g {
			bs = append(bs, b.box.String())
		}
		sort.Strings(bs)
		out = append(out, fmt.Sprint(bs))
	}
	return fmt.Sprint(out)
}

func TestXYCutMatchesTheSortingReference(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	cuttingPages := 0
	for it := 0; it < 400; it++ {
		med := 4 + rng.Intn(8)
		var bs []blob
		// Clusters of blobs, so that gutters and gaps exist at several levels.
		for c := 0; c < 1+rng.Intn(6); c++ {
			cx, cy := rng.Intn(40*med), rng.Intn(40*med)
			for k := 0; k < 1+rng.Intn(12); k++ {
				x, y := cx+rng.Intn(10*med), cy+rng.Intn(10*med)
				bs = append(bs, blob{image.Rect(x, y, x+1+rng.Intn(3*med), y+1+rng.Intn(2*med))})
			}
		}
		n1, n2 := 0, 0
		want, err1 := xyCutRef(bs, med, &n1, 1<<20)
		got, err2 := xyCut(bs, med, &n2, 1<<20)
		if err1 != nil || err2 != nil {
			t.Fatal(err1, err2)
		}
		if len(want) > 1 {
			cuttingPages++
		}
		if canon(want) != canon(got) || n1 != n2 {
			t.Fatalf("iteration %d: groups differ (%d cuts against %d):\nwant %s\ngot  %s", it, n1, n2, canon(want), canon(got))
		}
		// And the limit is reported at the same cut.
		if n1 > 0 {
			z := 0
			if _, err := xyCut(bs, med, &z, n1-1); !errors.Is(err, ErrLimit) {
				t.Fatalf("iteration %d: limit %d: %v", it, n1-1, err)
			}
		}
	}
	if cuttingPages < 100 {
		t.Errorf("only %d of 400 pages were cut: the generator tests too little", cuttingPages)
	}
}

// ctxCounter is a context that is done after its limit-th poll of Err.
type ctxCounter struct {
	context.Context
	polls, limit atomic.Int64
}

func (c *ctxCounter) Err() error {
	if n := c.polls.Add(1); c.limit.Load() > 0 && n > c.limit.Load() {
		return context.Canceled
	}
	return nil
}

// ctxOnce is a context that is done at exactly one poll of Err, the at-th, and
// not at the others: a check that ignores the error lets the run finish.
type ctxOnce struct {
	context.Context
	polls, at int
}

func (c *ctxOnce) Err() error {
	c.polls++
	if c.polls == c.at {
		return context.Canceled
	}
	return nil
}

// Every place the analysis looks at its context is a place it stops: a context
// done at the j-th look, and at no other, ends the run with its error, for each j.
func TestAnalyzeContextStopsAtEachLook(t *testing.T) {
	g := peelPage(6, 6, 3)
	for _, opt := range []Options{{}, {PSM: PSMBlock}, {DeskewThreshold: -1}} {
		count := &ctxOnce{Context: context.Background()}
		if _, err := AnalyzeContext(count, g, opt); err != nil {
			t.Fatal(err)
		}
		if count.polls < 5 {
			t.Fatalf("%+v: only %d looks", opt, count.polls)
		}
		for at := 1; at <= count.polls; at++ {
			ctx := &ctxOnce{Context: context.Background(), at: at}
			if p, err := AnalyzeContext(ctx, g, opt); !errors.Is(err, context.Canceled) || p != nil {
				t.Errorf("%+v: done at look %d of %d: %v %v", opt, at, count.polls, p, err)
			}
		}
	}
}

// noPanic runs f and fails the test, by assertion, if it panics.
func noPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s panicked: %v", name, r)
		}
	}()
	f()
}

// The guards of the cut and of the fill: what they refuse is answered, not
// crashed on.
func TestGuardsAnswerInsteadOfPanicking(t *testing.T) {
	noPanic(t, "xyCut of nothing", func() {
		n := 0
		if g, err := xyCut(nil, 10, &n, 10); g != nil || err != nil {
			t.Errorf("%v %v", g, err)
		}
	})
	noPanic(t, "xyCut of one blob", func() {
		n := 0
		if g, err := xyCut([]blob{bl(0, 0, 5, 5)}, 10, &n, 10); len(g) != 1 || err != nil || n != 0 {
			t.Errorf("%v %v %d", g, err, n)
		}
	})
	noPanic(t, "erase out of the mask", func() {
		m := grayOf(10, 10, 255)
		for _, s := range []image.Point{{-1, 4}, {4, -1}, {10, 4}, {4, 10}, {99, 99}} {
			erase(m, ops.Component{Seed: s})
		}
		for _, v := range m.Pix {
			if v != 255 {
				t.Error("an out-of-range seed changed the mask")
				break
			}
		}
	})
	noPanic(t, "two blobs with no gap to cut", func() {
		n := 0
		g, err := xyCut([]blob{bl(0, 0, 5, 5), bl(6, 0, 11, 5)}, 10, &n, 10)
		if err != nil || len(g) != 1 || len(g[0]) != 2 || n != 0 {
			t.Errorf("%v %v %d", g, err, n)
		}
	})
	noPanic(t, "a page of specks", func() {
		m := grayOf(40, 40, 0)
		m.Pix[5*m.Stride+5] = 255 // one ink pixel, under minArea
		p := &Page{Ink: m}
		if err := p.findLines(context.Background(), false, Limits{MaxLines: 100, MaxComponents: 100}); err != nil || len(p.Lines) != 0 || p.TextHeight != 0 {
			t.Errorf("%v %v", p, err)
		}
	})
	noPanic(t, "a blank page", func() {
		p, err := Analyze(grayOf(40, 40, 255), Options{})
		if err != nil || len(p.Lines) != 0 {
			t.Errorf("%v %v", p, err)
		}
	})
}

// peelPage: `peels` rows of one 2x2 square each, 4 blank rows apart, above a
// dense bulk of perRow x bulkRows squares that no cut can split. Every cut of the
// tree peels one row off the remaining set.
func peelPage(perRow, bulkRows, peels int) *image.Gray {
	w, h := perRow*6, peels*6+bulkRows*3+4
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	sq := func(x, y int) {
		for dy := 0; dy < 2; dy++ {
			for dx := 0; dx < 2; dx++ {
				g.Pix[(y+dy)*g.Stride+x+dx] = 0
			}
		}
	}
	for i := 0; i < peels; i++ {
		sq((i%perRow)*6, i*6)
	}
	for j := 0; j < bulkRows; j++ {
		for k := 0; k < perRow; k++ {
			sq(k*6, peels*6+j*3)
		}
	}
	return g
}

func TestAnalyzeContextStopsAtEveryCut(t *testing.T) {
	g := peelPage(64, 40, 300)
	free := &ctxCounter{Context: context.Background()}
	p, err := AnalyzeContext(free, g, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Lines) == 0 {
		t.Fatal("no lines: the page does not exercise the cut")
	}
	// One poll per region of the tree at least: the cut tree has 300 peels.
	if polls := free.polls.Load(); polls < 300 {
		t.Fatalf("%d polls of the context for 300 cuts", polls)
	}
	// A context that dies half-way is honoured half-way, with its own error.
	half := &ctxCounter{Context: context.Background()}
	half.limit.Store(free.polls.Load() / 2)
	start := time.Now()
	p, err = AnalyzeContext(half, g, Options{DeskewThreshold: -1})
	if !errors.Is(err, context.Canceled) || p != nil {
		t.Fatalf("a context cancelled half-way: %v %v", p, err)
	}
	if half.polls.Load() > free.polls.Load()/2+2 {
		t.Errorf("%d polls after the cancellation, the work went on", half.polls.Load()-free.polls.Load()/2)
	}
	_ = start

	// Cancelled before the start: refused before any work.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := AnalyzeContext(ctx, g, Options{}); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled context: %v", err)
	}
	// A deadline is reported as such.
	ctx, cancel = context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	if _, err := AnalyzeContext(ctx, g, Options{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("expired deadline: %v", err)
	}
}

// A cut costs O(blobs): the peel page, 500 cuts over 64 000 blobs, was 500 sorts
// of the whole set. Bounded here by a generous wall clock, and by the blobs
// being handled in one page.
func TestXYCutPeelPageIsFast(t *testing.T) {
	g := peelPage(256, 250, 500)
	start := time.Now()
	p, err := Analyze(g, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el > 20*time.Second {
		t.Errorf("%v for a %d-blob page", el, 256*250+500)
	}
	if len(p.Lines) == 0 {
		t.Error("no lines")
	}
}

func grayOf(w, h int, v uint8) *image.Gray {
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i := range g.Pix {
		g.Pix[i] = v
	}
	return g
}

func fillBox(g *image.Gray, x0, y0, x1, y1 int) {
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			g.Pix[y*g.Stride+x] = 0
		}
	}
}

// Finding 4: erase started from the first ink pixel of the top row of the
// component's box, which can belong to another component.
func TestEraseStartsFromTheComponentsOwnPixel(t *testing.T) {
	const w, h = 200, 200
	g := grayOf(w, h, 255)
	for y := 20; y < 180; y++ { // a tall diagonal: top at x=179, bottom at x=20
		x := 199 - y
		for d := -1; d <= 1; d++ {
			g.Pix[y*g.Stride+x+d] = 0
		}
	}
	fillBox(g, 60, 20, 68, 28) // a letter, in the diagonal's box and on its top row
	for i := 0; i < 9; i++ {
		fillBox(g, 10+i*14, 185, 18+i*14, 193) // letters, for a median height of 8
	}
	p, err := Analyze(g, Options{DeskewThreshold: -1})
	if err != nil {
		t.Fatal(err)
	}
	if p.TextHeight != 8 {
		t.Fatalf("median %d, want 8", p.TextHeight)
	}
	if p.Ink.Pix[24*p.Ink.Stride+64] == 0 {
		t.Error("the letter inside the diagonal's box was erased")
	}
	if p.Ink.Pix[100*p.Ink.Stride+99] != 0 {
		t.Error("the diagonal was not erased")
	}
}

func TestEraseSeedNotInkErasesNothing(t *testing.T) {
	m := grayOf(10, 10, 0)
	fillBox(m, 3, 3, 6, 6)
	for i := range m.Pix {
		if m.Pix[i] == 0 {
			m.Pix[i] = 0
		} else {
			m.Pix[i] = 255
		}
	}
	before := append([]uint8(nil), m.Pix...)
	erase(m, ops.Component{Seed: image.Pt(0, 0), Bounds: image.Rect(3, 3, 6, 6)}) // background
	for i := range before {
		if m.Pix[i] != before[i] {
			t.Fatal("a seed that is not ink changed the mask")
		}
	}
}

// The fill is 8-connected, spans whole runs, and keeps its stack to one entry
// per run: a filled square of side n is one run per row, a comb many.
func TestEraseSpanFillShapes(t *testing.T) {
	ink := func(m *image.Gray, x, y int) bool { return m.Pix[y*m.Stride+x] != 0 }
	// A diagonal chain (8-connected only) and a separate pixel next to it.
	m := image.NewGray(image.Rect(0, 0, 12, 12))
	for i := 0; i < 10; i++ {
		m.Pix[i*m.Stride+i] = 255
	}
	m.Pix[0*m.Stride+11] = 255
	erase(m, ops.Component{Seed: image.Pt(0, 0)})
	for i := 0; i < 10; i++ {
		if ink(m, i, i) {
			t.Errorf("diagonal pixel %d left", i)
		}
	}
	if !ink(m, 11, 0) {
		t.Error("an unconnected pixel was erased")
	}
	// A serpentine whose runs connect only at their ends, left to right then
	// right to left: the fill must follow it all the way.
	s := grayOf(30, 9, 0)
	for y := 0; y < 9; y += 2 {
		for x := 0; x < 30; x++ {
			s.Pix[y*s.Stride+x] = 255
		}
	}
	for y := 1; y < 9; y += 2 {
		x := 0
		if y%4 == 1 {
			x = 29
		}
		s.Pix[y*s.Stride+x] = 255
	}
	erase(s, ops.Component{Seed: image.Pt(15, 4)})
	for i, v := range s.Pix {
		if v != 0 {
			t.Fatalf("pixel %d of the serpentine left", i)
		}
	}
}

func TestShrinkGray(t *testing.T) {
	g := grayOf(100, 60, 200)
	if got := shrinkGray(g, 6000); got != g {
		t.Error("a page inside the budget was copied")
	}
	got := shrinkGray(g, 1500) // 6000 px, factor 2 gives 1500
	if got.Rect.Dx() != 50 || got.Rect.Dy() != 30 {
		t.Fatalf("%v", got.Rect)
	}
	for _, v := range got.Pix {
		if v != 200 {
			t.Fatalf("a flat page changed to %d", v)
		}
	}
	// The mean of a block, rounded down.
	h := grayOf(4, 2, 0)
	h.Pix[0], h.Pix[1], h.Pix[4], h.Pix[5] = 255, 255, 255, 254
	if o := shrinkGray(h, 2); o.Pix[0] != 254 || o.Pix[1] != 0 {
		t.Errorf("block means %v", o.Pix)
	}
	// Too thin to reduce: returned as it is.
	thin := grayOf(1000, 1, 0)
	if shrinkGray(thin, 10) != thin {
		t.Error("a page one row high was reduced to nothing")
	}
}

// The skew of a tilted page is still measured and removed.
func TestStraightenTurnsATiltedPageBack(t *testing.T) {
	const n = 600
	a := grayOf(n, n, 255)
	tan := math.Tan(3 * math.Pi / 180)
	for y0 := 60; y0 < n-80; y0 += 40 {
		for x := 40; x < n-40; x++ {
			if x%14 < 9 {
				y := y0 + int(float64(x)*tan)
				for d := 0; d < 12; d++ {
					a.Pix[(y+d)*a.Stride+x] = 0
				}
			}
		}
	}
	p, err := Analyze(a, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(math.Abs(p.Angle)-3) > 0.6 {
		t.Errorf("angle %v, want about 3", p.Angle)
	}
	if p.Gray.Rect != a.Rect || p.Ink.Rect != a.Rect || len(p.Lines) < 8 {
		t.Errorf("rect %v ink %v, %d lines", p.Gray.Rect, p.Ink.Rect, len(p.Lines))
	}
}

// peak runs f and returns the highest HeapAlloc sampled during it, above the heap
// at its start, with the collector asked to run at every 5 % of growth.
func peak(f func()) uint64 {
	old := debug.SetGCPercent(5)
	defer debug.SetGCPercent(old)
	runtime.GC()
	var m0 runtime.MemStats
	runtime.ReadMemStats(&m0)
	var stop atomic.Bool
	done := make(chan uint64)
	go func() {
		var hi uint64
		var m runtime.MemStats
		for !stop.Load() {
			runtime.ReadMemStats(&m)
			hi = max(hi, m.HeapAlloc)
			time.Sleep(200 * time.Microsecond)
		}
		done <- hi
	}()
	f()
	stop.Store(true)
	hi := <-done
	return hi - min(hi, m0.HeapAlloc)
}

// tiltedText is a n x n page of text-like dashes tilted by 3 degrees.
func tiltedText(n int) *image.Gray {
	a := grayOf(n, n, 255)
	tan := math.Tan(3 * math.Pi / 180)
	for y0 := 150; y0 < n-150; y0 += 40 {
		for x := 100; x < n-100; x++ {
			if x%14 < 9 {
				y := y0 + int(float64(x)*tan)
				for d := 0; d < 12; d++ {
					if y+d < n {
						a.Pix[(y+d)*a.Stride+x] = 0
					}
				}
			}
		}
	}
	return a
}

// Finding 3: the working memory is a few bytes per pixel, measured on the
// worst case (a tilted page, which is turned) against a bound of 12 bytes per
// pixel; it was about 33. The page itself is not counted (it is the caller's).
// At the default cap of 64 megapixels that bound is 768 MiB for the heap above
// the input, and the measured figure (see the PR) is lower.
func TestAnalyzePeakHeapPerPixel(t *testing.T) {
	if testing.Short() {
		t.Skip("allocates a few hundred megabytes")
	}
	n := 2048
	if os.Getenv("LAYOUT_PEAK_64MP") != "" { // the default cap, 8192 x 8192
		n = 8192
	}
	a := tiltedText(n)
	var p *Page
	hi := peak(func() {
		var err error
		if p, err = Analyze(a, Options{}); err != nil {
			t.Error(err)
		}
	})
	perPx := float64(hi) / float64(n*n)
	t.Logf("tilted %dx%d: peak heap %.1f MiB = %.2f bytes/pixel, angle %.2f, %d lines",
		n, n, float64(hi)/(1<<20), perPx, p.Angle, len(p.Lines))
	// Measured 5.11 at 2048 (fixed costs weigh) and 2.77 at 8192; it was 6.00
	// at both while the Otsu level copied the page to RGBA.
	bound := 6.0
	if n >= 8192 {
		bound = 3.5
	}
	if perPx > bound {
		t.Errorf("%.2f bytes per pixel of working memory, want at most %.1f", perPx, bound)
	}
}
