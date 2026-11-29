// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package ocr

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"image"
	"io"
	"runtime"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/go-images/ocr/layout"
	"github.com/go-images/ocr/lstm"
)

// Regression tests of the security review, round 1 (findings 1, 5 and 6).

// Finding 1: the margin of a line crop was a quarter of its height, so the crop
// was quadratic in the height of the line, and it was allocated before the limit
// was looked at.
func TestCropSizeCapsThePadAndRefusesBeforeAllocating(t *testing.T) {
	// The margin is a quarter of the height, at least 4 and at most maxPad.
	for _, c := range []struct{ dy, pad int }{{1, 4}, {16, 4}, {40, 10}, {256, 64}, {257, 64}, {4000, 64}, {1 << 20, 64}} {
		pad, w, h, err := cropSize(image.Rect(0, 0, 100, c.dy), 1<<62)
		if err != nil || pad != c.pad || w != 100+2*c.pad || h != c.dy+2*c.pad {
			t.Errorf("height %d: pad %d crop %dx%d %v, want pad %d", c.dy, pad, w, h, err, c.pad)
		}
	}
	// The crop is linear in the box now: a 100 x 4000 line is 0.9 megapixel, not
	// the (100+2000) x (4000+2000) = 12.6 it was.
	if _, w, h, _ := cropSize(image.Rect(0, 0, 100, 4000), 1<<62); w*h > 1_000_000 {
		t.Errorf("crop %dx%d", w, h)
	}

	// At the limit is accepted, one over is ErrLimit.
	box := image.Rect(0, 0, 20, 40) // pad 10: crop 40 x 60
	if _, _, _, err := cropSize(box, 2400); err != nil {
		t.Errorf("at the limit: %v", err)
	}
	if _, _, _, err := cropSize(box, 2399); !errors.Is(err, ErrLimit) {
		t.Errorf("one over the limit: %v", err)
	}
	// A product beyond 32 bits is refused, not wrapped to something small (the
	// int product of 1<<20 by 1<<20 is 0 on a 32-bit machine).
	huge := image.Rect(0, 0, 1<<20, 1<<20)
	if _, _, _, err := cropSize(huge, DefaultMaxCropPixels); !errors.Is(err, ErrLimit) {
		t.Errorf("1M x 1M line: %v", err)
	}

	// The refusal costs nothing: no crop is made (a handful of allocations for
	// the error, never the megapixels of the crop).
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	for i := 0; i < 100; i++ {
		_, _, _, _ = cropSize(image.Rect(0, 0, 30000, 30000), DefaultMaxCropPixels)
	}
	runtime.ReadMemStats(&m1)
	if d := m1.TotalAlloc - m0.TotalAlloc; d > 1<<20 {
		t.Errorf("100 refusals allocated %d bytes", d)
	}
}

func TestScaledColumnsIsSafeOn32Bits(t *testing.T) {
	// 1<<26 x 48 is 3.2e9, over the 2^31 of a 32-bit int.
	if got, want := scaledColumns(1<<26, 1, 48), int64(1<<26)*48; got != want {
		t.Errorf("%d, want %d", got, want)
	}
	if got := scaledColumns(300, 0, 48); got != 300*48 { // a zero height is one
		t.Errorf("zero height: %d", got)
	}
	if got := scaledColumns(300, 96, 48); got != 150 {
		t.Errorf("%d, want 150", got)
	}
}

// The word boxes are computed in 64 bits too: step x cropW is over 2^31 for a
// wide crop.
func TestSplitWordsBoxIsSafeOn32Bits(t *testing.T) {
	const cropW = 1 << 28
	line := &lstm.Line{Steps: 16, Chars: []lstm.Char{{Text: "x", X0: 8, X1: 12}}}
	box := image.Rect(0, 0, cropW, 10)
	ws := splitWords(line, cropW, box, 0)
	if len(ws) != 1 || ws[0].Box.Min.X != cropW/2 || ws[0].Box.Max.X != cropW*3/4 {
		t.Errorf("%v", ws)
	}
}

func TestRecognizeRefusesAWideCropAndANegativeLimit(t *testing.T) {
	rec, _ := loadRec(t)
	// A line of ink 10 wide and 30000 high: its crop is 138 x 30128, 4 megapixels.
	g := image.NewGray(image.Rect(0, 0, 10, 30000))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	for y := 100; y < 29900; y++ {
		for x := 2; x < 8; x++ {
			g.Pix[y*g.Stride+x] = 0
		}
	}
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	_, err := Recognize(context.Background(), rec, g, Options{PSM: PSMLine, Limits: Limits{MaxCropPixels: 1 << 20}})
	runtime.ReadMemStats(&m1)
	if !errors.Is(err, ErrLimit) || !strings.Contains(err.Error(), "line 0") {
		t.Fatalf("MaxCropPixels: %v", err)
	}
	if d := m1.TotalAlloc - m0.TotalAlloc; d > 64<<20 {
		t.Errorf("the refused page allocated %d MiB", d>>20)
	}
	if _, err := Recognize(context.Background(), rec, g, Options{Limits: Limits{MaxCropPixels: -1}}); !errors.Is(err, layout.ErrOptions) {
		t.Errorf("negative MaxCropPixels: %v", err)
	}
}

// Finding 5: invalid UTF-8, NUL, ESC and the other controls from the model.
func TestCleanText(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"", ""},
		{"plain text é€漢", "plain text é€漢"},
		{"a\x00b", "ab"},
		{"\x1b[2J", "[2J"},
		{"a\x08\x7fb\x9bc", "abc"}, // backspace, DEL, a C1 control
		{"a\xffb\xc3", "ab"},       // invalid UTF-8, a truncated sequence
		{"\xef\xbf\xbd", "�"},      // a real U+FFFD is text
		{"a b c", "abc"},           // line and paragraph separators
		{"a‮b‪c⁦d⁩", "abcd"},       // bidi overrides and isolates
		{"a﷐b￾c\U0001ffff", "abc"}, // non-characters
		{"a‎b", "a‎b"},             // a directional mark is text
	} {
		if got := CleanText(c.in); got != c.want {
			t.Errorf("CleanText(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestSplitWordsCleansItsText(t *testing.T) {
	line := &lstm.Line{Steps: 10, Chars: []lstm.Char{
		{Text: "a", X0: 0, X1: 1}, {Text: "\x00", X0: 1, X1: 2}, {Text: "b\x1b", X0: 2, X1: 3},
		{Text: " ", X0: 3, X1: 4}, {Text: "\xff", X0: 4, X1: 5}, {Text: "c", X0: 5, X1: 6},
	}}
	ws := splitWords(line, 40, image.Rect(0, 0, 40, 10), 0)
	if len(ws) != 2 || ws[0].Text != "ab" || ws[1].Text != "c" {
		t.Errorf("%+v", ws)
	}
	// Nothing printable at all: no word.
	if ws := splitWords(&lstm.Line{Steps: 4, Chars: []lstm.Char{{Text: "\x00\x1b", X0: 0, X1: 1}}}, 40, image.Rect(0, 0, 40, 10), 0); len(ws) != 0 {
		t.Errorf("a word of controls: %+v", ws)
	}
}

// ctxOnce is a context that is done at exactly one poll of Err, the at-th.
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

// inkRows is a white page with `rows` rows of 8 glyph-sized black boxes.
func inkRows(rows int) *image.Gray {
	g := image.NewGray(image.Rect(0, 0, 160, 20+rows*30))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	for r := 0; r < rows; r++ {
		for k := 0; k < 8; k++ {
			for y := 10 + r*30; y < 24+r*30; y++ {
				for x := 10 + k*16; x < 20+k*16; x++ {
					g.Pix[y*g.Stride+x] = 0
				}
			}
		}
	}
	return g
}

// Every look at the context, in the entry, the layout and before each line, ends
// the page with the context's error, and the decoder's failure is the line's.
func TestRecognizeStopsAtEachLook(t *testing.T) {
	rec, _ := loadRec(t)
	g := inkRows(2)
	count := &ctxOnce{Context: context.Background()}
	if _, err := Recognize(count, rec, g, Options{}); err != nil {
		t.Fatal(err)
	}
	for at := 1; at <= count.polls; at++ {
		ctx := &ctxOnce{Context: context.Background(), at: at}
		if p, err := Recognize(ctx, rec, g, Options{}); !errors.Is(err, context.Canceled) || p != nil {
			t.Errorf("done at look %d of %d: %v %v", at, count.polls, p, err)
		}
	}

	boom := errors.New("decoder failed")
	old := decodeBeam
	decodeBeam = func(*lstm.Recognizer, *lstm.Output, int) (*lstm.Line, error) { return nil, boom }
	defer func() { decodeBeam = old }()
	if _, err := Recognize(context.Background(), rec, g, Options{}); !errors.Is(err, boom) || !strings.Contains(err.Error(), "line 0") {
		t.Errorf("decoder failure: %v", err)
	}
}

// The refusals answer with an error and no page, and never crash.
func TestRecognizeRefusalsAnswer(t *testing.T) {
	rec, _ := loadRec(t)
	g := inkRows(1)
	if p, err := Recognize(context.Background(), nil, g, Options{}); err == nil || p != nil {
		t.Errorf("nil recogniser: %v %v", p, err)
	}
	if p, err := Recognize(context.Background(), rec, nil, Options{}); err == nil || p != nil {
		t.Errorf("nil image: %v %v", p, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if ws, err := RecognizePage(ctx, rec, g, Options{}); !errors.Is(err, context.Canceled) || ws != nil {
		t.Errorf("RecognizePage on a done context: %v %v", ws, err)
	}
	if ws, err := RecognizePage(context.Background(), rec, g, Options{Layout: layout.Limits{MaxPixels: 10}}); !errors.Is(err, layout.ErrLimit) || ws != nil {
		t.Errorf("RecognizePage over the layout limit: %v %v", ws, err)
	}
	if p, err := Recognize(context.Background(), rec, g, Options{Layout: layout.Limits{MaxPixels: 10}}); !errors.Is(err, layout.ErrLimit) || p != nil {
		t.Errorf("Recognize over the layout limit: %v %v", p, err)
	}
	if ws := splitWords(&lstm.Line{Steps: 0, Chars: []lstm.Char{{Text: "x"}}}, 40, image.Rect(0, 0, 40, 10), 0); len(ws) != 0 {
		t.Errorf("a line of no steps: %+v", ws)
	}
}

func TestHOCRHasNoControlCharacters(t *testing.T) {
	p := &Page{Bounds: image.Rect(0, 0, 100, 50), Words: []Word{
		{Text: "a\x00b\x1b[2J\x08<script>\xff", Box: image.Rect(1, 2, 30, 20), Baseline: 18, Conf: 90},
	}}
	var buf bytes.Buffer
	if err := WriteHOCR(&buf, p); err != nil {
		t.Fatal(err)
	}
	out := buf.Bytes()
	if !utf8.Valid(out) || bytes.ContainsAny(out, "\x00\x08\x1b\xff") {
		t.Errorf("control bytes in\n%q", out)
	}
	if !strings.Contains(string(out), "ab[2J&lt;script&gt;") {
		t.Errorf("text lost in\n%s", out)
	}
	// And the document is well formed XML, which a NUL or an ESC makes it not be.
	dec := xml.NewDecoder(bytes.NewReader(out))
	dec.Strict = false
	for {
		if _, err := dec.Token(); err != nil {
			if err != io.EOF {
				t.Fatalf("not well formed: %v", err)
			}
			break
		}
	}
}
