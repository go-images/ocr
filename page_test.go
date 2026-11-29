// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package ocr

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"image"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/go-images/ocr/internal/modelcache"
	"github.com/go-images/ocr/internal/pagegen"
	"github.com/go-images/ocr/layout"
	"github.com/go-images/ocr/lstm"
	"github.com/go-images/ocr/traineddata"
)

func loadRec(t *testing.T) (*lstm.Recognizer, string) {
	t.Helper()
	p, err := modelcache.Path()
	if err != nil {
		t.Skipf("model unavailable offline: %v", err)
	}
	b, err := os.ReadFile(p)
	if err != nil {
		t.Skip(err)
	}
	m, err := traineddata.Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	r, err := lstm.New(m)
	if err != nil {
		t.Fatal(err)
	}
	return r, p
}

func lev[T comparable](a, b []T) int {
	prev := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		cur := make([]int, len(b)+1)
		cur[0] = i
		for j := 1; j <= len(b); j++ {
			c := 1
			if a[i-1] == b[j-1] {
				c = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+c)
		}
		prev = cur
	}
	return prev[len(b)]
}

// rates returns the character and word error rates of got against want, white
// space collapsed.
func rates(got, want string) (cer, wer float64) {
	g, w := strings.Join(strings.Fields(got), " "), strings.Join(strings.Fields(want), " ")
	cer = float64(lev([]rune(g), []rune(w))) / float64(max(len([]rune(w)), 1))
	wer = float64(lev(strings.Fields(g), strings.Fields(w))) / float64(max(len(strings.Fields(w)), 1))
	return
}

func words(ws []Word) string {
	var sb strings.Builder
	for i, w := range ws {
		if i > 0 {
			if w.Line != ws[i-1].Line || w.Block != ws[i-1].Block {
				sb.WriteByte('\n')
			} else {
				sb.WriteByte(' ')
			}
		}
		sb.WriteString(w.Text)
	}
	return sb.String()
}

func TestRecognizeSyntheticPages(t *testing.T) {
	rec, _ := loadRec(t)
	docs, err := pagegen.Set()
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range docs {
		t.Run(d.Name, func(t *testing.T) {
			p, err := Recognize(context.Background(), rec, d.Image, Options{})
			if err != nil {
				t.Fatal(err)
			}
			cer, wer := rates(words(p.Words), d.Truth)
			t.Logf("%s: CER %.2f%% WER %.2f%% (%d words, angle %.2f)", d.Name, 100*cer, 100*wer, len(p.Words), p.Angle)
			if cer > 0.03 {
				t.Errorf("CER %.3f over 3%%\n%s", cer, words(p.Words))
			}
			for i, w := range p.Words {
				if w.Box.Empty() || !w.Box.In(p.Bounds) {
					t.Errorf("word %d %q: box %v outside %v", i, w.Text, w.Box, p.Bounds)
				}
				if w.Baseline < w.Box.Min.Y || w.Baseline > w.Box.Max.Y+w.Box.Dy() {
					t.Errorf("word %d %q: baseline %d far from box %v", i, w.Text, w.Baseline, w.Box)
				}
				if w.Conf < 0 || w.Conf > 100 {
					t.Errorf("word %d: conf %d", i, w.Conf)
				}
				if i > 0 && w.Line == p.Words[i-1].Line && w.Box.Min.X < p.Words[i-1].Box.Min.X {
					t.Errorf("word %d %q: out of order within its line", i, w.Text)
				}
			}
		})
	}
}

func TestColumnsAreReadInOrder(t *testing.T) {
	rec, _ := loadRec(t)
	docs, _ := pagegen.Set()
	for _, d := range docs {
		if d.Name != "columns2" {
			continue
		}
		p, err := Recognize(context.Background(), rec, d.Image, Options{})
		if err != nil {
			t.Fatal(err)
		}
		blocks := map[int]bool{}
		for _, w := range p.Words {
			blocks[w.Block] = true
		}
		if len(blocks) < 2 {
			t.Errorf("columns merged: %d block(s)", len(blocks))
		}
		got := words(p.Words)
		if i, j := strings.Index(got, "best of times"), strings.Index(got, "spring of hope"); i < 0 || j < 0 || i > j {
			t.Errorf("left column not before right:\n%s", got)
		}
	}
}

func TestRecognizePSMLineAndBlock(t *testing.T) {
	rec, _ := loadRec(t)
	g, _, err := pagegen.Render(700, 80, 30, []pagegen.Text{{X: 20, Y: 15, Lines: []string{"Invoice No. 2024-0017 due"}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, psm := range []int{PSMLine, PSMBlock, PSMAuto} {
		ws, err := RecognizePage(context.Background(), rec, g, Options{PSM: psm})
		if err != nil {
			t.Fatalf("psm %d: %v", psm, err)
		}
		if got := words(ws); got != "Invoice No. 2024-0017 due" {
			t.Errorf("psm %d: %q", psm, got)
		}
	}
}

func TestRecognizeBlankPage(t *testing.T) {
	rec, _ := loadRec(t)
	g := image.NewGray(image.Rect(0, 0, 200, 100))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	p, err := Recognize(context.Background(), rec, g, Options{})
	if err != nil || len(p.Words) != 0 {
		t.Fatalf("blank page: %v, %d words", err, len(p.Words))
	}
	var buf bytes.Buffer
	if err := WriteHOCR(&buf, p); err != nil {
		t.Fatal(err)
	}
}

func TestRecognizeRefusals(t *testing.T) {
	rec, _ := loadRec(t)
	docs, _ := pagegen.Set()
	img := docs[0].Image
	bg := context.Background()
	if _, err := Recognize(bg, nil, img, Options{}); err == nil {
		t.Error("nil recogniser accepted")
	}
	if _, err := Recognize(bg, rec, nil, Options{}); err == nil {
		t.Error("nil image accepted")
	}
	for _, o := range []Options{
		{Limits: Limits{MaxWords: -1}}, {Limits: Limits{MaxColumns: -1}}, {Limits: Limits{MaxBeamSteps: -1}},
		{PSM: 99},
	} {
		if _, err := Recognize(bg, rec, img, o); !errors.Is(err, layout.ErrOptions) {
			t.Errorf("%+v: got %v, want ErrOptions", o, err)
		}
	}
	if _, err := Recognize(bg, rec, img, Options{Limits: Limits{MaxWords: 5}}); !errors.Is(err, ErrLimit) {
		t.Errorf("MaxWords: got %v", err)
	}
	if _, err := Recognize(bg, rec, img, Options{Limits: Limits{MaxColumns: 100}}); !errors.Is(err, ErrLimit) {
		t.Errorf("MaxColumns: got %v", err)
	}
	if _, err := Recognize(bg, rec, img, Options{Limits: Limits{Layout: layout.Limits{MaxPixels: 1000}}}); !errors.Is(err, ErrLimit) {
		t.Errorf("MaxPixels: got %v", err)
	}
	if _, err := Recognize(bg, rec, img, Options{Limits: Limits{MaxBeamSteps: 3}}); err == nil {
		t.Error("MaxBeamSteps 3 accepted")
	}
	ctx, cancel := context.WithCancel(bg)
	cancel()
	if _, err := Recognize(ctx, rec, img, Options{}); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: got %v", err)
	}
	dl, cancel2 := context.WithTimeout(bg, time.Nanosecond)
	defer cancel2()
	time.Sleep(time.Millisecond)
	if _, err := Recognize(dl, rec, img, Options{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("deadline: got %v", err)
	}
}

func TestHOCRIsWellFormed(t *testing.T) {
	rec, _ := loadRec(t)
	docs, _ := pagegen.Set()
	var d pagegen.Doc
	for _, x := range docs {
		if x.Name == "columns2" {
			d = x
		}
	}
	p, err := Recognize(context.Background(), rec, d.Image, Options{})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := WriteHOCR(&buf, p); err != nil {
		t.Fatal(err)
	}
	dec := xml.NewDecoder(&buf)
	dec.Strict = false
	counts := map[string]int{}
	for {
		tok, err := dec.Token()
		if err != nil {
			if err.Error() != "EOF" {
				t.Fatalf("not well formed: %v", err)
			}
			break
		}
		if se, ok := tok.(xml.StartElement); ok {
			for _, a := range se.Attr {
				if a.Name.Local == "class" {
					counts[a.Value]++
				}
			}
		}
	}
	if counts["ocr_page"] != 1 || counts["ocrx_word"] != len(p.Words) || counts["ocr_carea"] < 2 || counts["ocr_line"] < 5 {
		t.Errorf("hOCR classes %v for %d words", counts, len(p.Words))
	}
}

func TestHOCREscapes(t *testing.T) {
	p := &Page{Bounds: image.Rect(0, 0, 100, 50), Words: []Word{
		{Text: "a<b&c", Box: image.Rect(1, 2, 30, 20), Baseline: 18, Conf: 90},
		{Text: "x", Box: image.Rect(40, 2, 50, 20), Baseline: 18, Conf: 80, Line: 0},
		{Text: "y", Box: image.Rect(1, 30, 20, 45), Baseline: 44, Conf: 70, Line: 1, Block: 1},
	}}
	var buf bytes.Buffer
	if err := WriteHOCR(&buf, p); err != nil {
		t.Fatal(err)
	}
	s := buf.String()
	for _, want := range []string{"a&lt;b&amp;c", "bbox 1 2 30 20", "x_wconf 90", "baseline 0 -2", "block_1_2", "bbox 0 0 100 50"} {
		if !strings.Contains(s, want) {
			t.Errorf("missing %q in\n%s", want, s)
		}
	}
	if err := WriteHOCR(failWriter{}, p); err == nil {
		t.Error("write error swallowed")
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

func TestHelpers(t *testing.T) {
	if confidence(0) != 100 || confidence(-1) != 95 || confidence(-100) != 0 || confidence(5) != 100 {
		t.Error("confidence")
	}
	g := image.NewGray(image.Rect(0, 0, 20, 20))
	pad, cw, ch, err := cropSize(image.Rect(5, 5, 15, 15), 1<<20)
	if err != nil || pad != 4 || cw != 18 || ch != 18 {
		t.Errorf("cropSize %d %d %d %v", pad, cw, ch, err)
	}
	c := cropLine(g, image.Rect(5, 5, 15, 15), pad)
	if c.Bounds().Dx() != 18 || c.Bounds().Dy() != 18 || c.Pix[0] != 255 || c.Pix[4*c.Stride+4] != 0 {
		t.Errorf("cropLine %v", c.Bounds())
	}
	if pad, _, _, _ := cropSize(image.Rect(0, 0, 4, 40), 1<<20); pad != 10 {
		t.Errorf("pad %d", pad)
	}
	ink := image.NewGray(image.Rect(0, 0, 20, 20))
	box := image.Rect(2, 2, 18, 18)
	if tighten(ink, box) != box {
		t.Error("tighten of empty ink")
	}
	ink.Pix[5*ink.Stride+8], ink.Pix[9*ink.Stride+10] = 255, 255
	if got := tighten(ink, box); got != image.Rect(2, 5, 18, 10) {
		t.Errorf("tighten %v", got)
	}
	// Ink in rows 2..11, descender only row 12..13.
	for y := 2; y < 12; y++ {
		for x := 4; x < 14; x++ {
			ink.Pix[y*ink.Stride+x] = 255
		}
	}
	ink.Pix[12*ink.Stride+6], ink.Pix[13*ink.Stride+6] = 255, 255
	if b := baseline(ink, image.Rect(0, 0, 20, 16)); b != 12 {
		t.Errorf("baseline %d", b)
	}
	if b := baseline(image.NewGray(image.Rect(0, 0, 4, 9)), image.Rect(0, 0, 4, 9)); b != 9 {
		t.Errorf("empty baseline %d", b)
	}
	if got := splitWords(&lstm.Line{}, 10, box, 4); got != nil {
		t.Error("no steps")
	}
	line := &lstm.Line{Steps: 10, Chars: []lstm.Char{
		{Text: "a", Cert: -0.1, X0: 0, X1: 1}, {Text: "b", Cert: -0.4, X0: 1, X1: 2},
		{Text: " ", X0: 2, X1: 3}, {Text: ""}, {Text: " ", X0: 3, X1: 4},
		{Text: "c", Cert: -0.2, X0: 5, X1: 6},
	}}
	ws := splitWords(line, 40, image.Rect(10, 0, 50, 10), 4)
	if len(ws) != 2 || ws[0].Text != "ab" || ws[1].Text != "c" || ws[0].Conf != 98 {
		t.Fatalf("words %+v", ws)
	}
	edge := splitWords(&lstm.Line{Steps: 10, Chars: []lstm.Char{{Text: "z", X0: 11, X1: 12}}}, 40, image.Rect(10, 0, 50, 10), 4)
	if len(edge) != 1 || edge[0].Box != image.Rect(49, 0, 50, 10) {
		t.Errorf("word at the right edge: %+v", edge)
	}
	if got := tighten(ink, image.Rect(-5, -5, 30, 30)); got.Empty() || !got.In(ink.Bounds()) {
		t.Errorf("tighten outside the ink: %v", got)
	}
	if ws[0].Box.Min.X != 10 || ws[0].Box.Max.X != 14 || ws[1].Box.Min.X != 26 {
		t.Errorf("boxes %v %v", ws[0].Box, ws[1].Box)
	}
}

// TestAgainstTesseract compares the page path with `tesseract page.png out hocr`
// on the synthetic pages: it logs both engines' CER and WER against the text the
// pages hold, and fails when this package is over 2 points of CER behind
// tesseract on a page. It needs tesseract on the PATH and runs only then.
func TestAgainstTesseract(t *testing.T) {
	bin, err := exec.LookPath("tesseract")
	if err != nil {
		t.Skip("tesseract not installed")
	}
	rec, model := loadRec(t)
	dir := t.TempDir()
	tess := filepath.Join(dir, "tessdata")
	if err := os.Mkdir(tess, 0o755); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(model)
	if err := os.WriteFile(filepath.Join(tess, "eng.traineddata"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	docs, err := pagegen.Set()
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range docs {
		var pb bytes.Buffer
		if err := png.Encode(&pb, d.Image); err != nil {
			t.Fatal(err)
		}
		in := filepath.Join(dir, d.Name+".png")
		if err := os.WriteFile(in, pb.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(bin, in, "stdout", "-l", "eng", "--tessdata-dir", tess, "--psm", "3").Output()
		if err != nil {
			t.Fatalf("tesseract: %v", err)
		}
		p, err := Recognize(context.Background(), rec, d.Image, Options{})
		if err != nil {
			t.Fatal(err)
		}
		oc, ow := rates(words(p.Words), d.Truth)
		tc, tw := rates(string(out), d.Truth)
		t.Logf("%-10s ours CER %5.2f%% WER %5.2f%% | tesseract CER %5.2f%% WER %5.2f%%", d.Name, 100*oc, 100*ow, 100*tc, 100*tw)
		if oc > tc+0.02 {
			t.Errorf("%s: CER %.2f%% is over tesseract's %.2f%% by more than 2 points", d.Name, 100*oc, 100*tc)
		}
	}
}

// afterCtx reports no error for its first n Err calls and Canceled after.
type afterCtx struct {
	context.Context
	n int
}

func (c *afterCtx) Err() error {
	if c.n > 0 {
		c.n--
		return nil
	}
	return context.Canceled
}

func TestCancelledAtEachCheck(t *testing.T) {
	rec, _ := loadRec(t)
	docs, _ := pagegen.Set()
	img := docs[1].Image
	// Cancelled on the second look: past the entry check, before the first line.
	if _, err := Recognize(&afterCtx{Context: context.Background(), n: 1}, rec, img, Options{}); !errors.Is(err, context.Canceled) {
		t.Errorf("before the first line: %v", err)
	}
	// Cancelled on the third look: after one line was read.
	if _, err := Recognize(&afterCtx{Context: context.Background(), n: 2}, rec, img, Options{}); !errors.Is(err, context.Canceled) {
		t.Errorf("between lines: %v", err)
	}
	// A page with no line is still refused when cancelled on entry.
	blank := image.NewGray(image.Rect(0, 0, 50, 50))
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Recognize(cctx, rec, blank, Options{}); !errors.Is(err, context.Canceled) {
		t.Errorf("blank page, cancelled: %v", err)
	}
	if ws, err := RecognizePage(cctx, rec, img, Options{}); err == nil || ws != nil {
		t.Errorf("RecognizePage on error: %v %v", ws, err)
	}
}

// A line too wide for the network is refused by the forward pass, and the error
// names the line.
func TestForwardRefusalIsReported(t *testing.T) {
	rec, _ := loadRec(t)
	const w, h = 70000, 30
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	for x := 20; x+8 < w-20; x += 14 {
		for y := 8; y < 22; y++ {
			for dx := 0; dx < 8; dx++ {
				g.Pix[y*g.Stride+x+dx] = 0
			}
		}
	}
	_, err := Recognize(context.Background(), rec, g, Options{PSM: PSMLine})
	if !errors.Is(err, lstm.ErrImage) || !strings.Contains(err.Error(), "line 0") {
		t.Errorf("wide line: %v", err)
	}
}

func TestSplitWordsNoSteps(t *testing.T) {
	line := &lstm.Line{Chars: []lstm.Char{{Text: "a", X0: 0, X1: 1}}}
	if got := splitWords(line, 40, image.Rect(10, 0, 50, 10), 4); got != nil {
		t.Errorf("zero steps: %v", got)
	}
}
