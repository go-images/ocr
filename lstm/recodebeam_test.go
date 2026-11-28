// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"errors"
	"image"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

func readLine(t *testing.T, name string) (img *os.File, want string) {
	t.Helper()
	f, err := os.Open(filepath.Join("testdata", "lines", name+".png"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join("testdata", "lines", name+".txt"))
	if err != nil {
		t.Fatal(err)
	}
	return f, strings.TrimSpace(string(b))
}

// TestBeamOracleLines: the beam search reads every one of the ten recorded
// lines exactly as `tesseract --psm 7` did, which the greedy pass does not
// (line03, below).
func TestBeamOracleLines(t *testing.T) {
	r := loadRecognizer(t)
	for i := 0; i < wantLines; i++ {
		name := "line0" + string(rune('0'+i))
		f, want := readLine(t, name)
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		line, err := r.RecognizeBeam(img)
		if err != nil {
			t.Fatal(err)
		}
		if got := line.Text(); got != want {
			t.Errorf("%s: beam %q, tesseract %q", name, got, want)
		}
	}
}

// TestBeamClosesLine03 is the miss of phase 1: greedy keeps an "@" that the
// network is not sure of, and the beam search drops it.
func TestBeamClosesLine03(t *testing.T) {
	r := loadRecognizer(t)
	f, want := readLine(t, "line03")
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	greedy, err := r.Recognize(img)
	if err != nil {
		t.Fatal(err)
	}
	line, err := r.RecognizeBeam(img)
	if err != nil {
		t.Fatal(err)
	}
	if greedy == want {
		t.Fatalf("control failed: greedy already reads %q", want)
	}
	if line.Text() != want {
		t.Fatalf("beam %q, tesseract %q (greedy %q)", line.Text(), want, greedy)
	}
	t.Logf("greedy %q, beam %q, tesseract %q", greedy, line.Text(), want)
}

func TestBeamCharExtents(t *testing.T) {
	r := loadRecognizer(t)
	f, want := readLine(t, "line00")
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	line, err := r.RecognizeBeam(img)
	if err != nil {
		t.Fatal(err)
	}
	if line.Text() != want {
		t.Fatalf("%q != %q", line.Text(), want)
	}
	prev := 0
	for i, c := range line.Chars {
		if c.X0 != prev || c.X1 <= c.X0 || c.X1 > line.Steps {
			t.Errorf("char %d %q: [%d,%d) after %d of %d steps", i, c.Text, c.X0, c.X1, prev, line.Steps)
		}
		if c.Cert > 0 || c.Cert < -20*float32(beamDictRatio)*10 {
			t.Errorf("char %d: certainty %v", i, c.Cert)
		}
		prev = c.X1
	}
	if prev != line.Steps {
		t.Errorf("extents end at %d of %d steps", prev, line.Steps)
	}
}

func TestMinHeapMatchesSort(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for round := 0; round < 200; round++ {
		h := &minHeap[int]{less: func(a, b int) bool { return a < b }}
		var all []int
		for i := rng.Intn(40); i > 0; i-- {
			v := rng.Intn(20)
			h.push(v)
			all = append(all, v)
			if rng.Intn(4) == 0 {
				all = removeMin(all)
				h.pop()
			}
			if len(all) > 0 && rng.Intn(5) == 0 {
				// A reshuffle after lowering one element.
				i := rng.Intn(h.size())
				old := h.a[i]
				h.a[i] = old - 7
				for k := range all {
					if all[k] == old {
						all[k] = old - 7
						break
					}
				}
				h.reshuffle(i)
			}
		}
		sort.Ints(all)
		for _, want := range all {
			if got := h.pop(); got != want {
				t.Fatalf("round %d: pop %d, want %d", round, got, want)
			}
		}
		if h.size() != 0 {
			t.Fatalf("heap not empty")
		}
	}
}

func removeMin(a []int) []int {
	if len(a) == 0 {
		return a
	}
	m := 0
	for i, v := range a {
		if v < a[m] {
			m = i
		}
	}
	return append(a[:m], a[m+1:]...)
}

func TestBeamTables(t *testing.T) {
	// ids 0..3 with codes: [1], [2 3], [2 4], [5 6 7]
	rc := &traineddata.Recoder{Encoder: []traineddata.Code{
		{Len: 1, V: [traineddata.MaxCodeLen]int32{1}},
		{Len: 2, V: [traineddata.MaxCodeLen]int32{2, 3}},
		{Len: 2, V: [traineddata.MaxCodeLen]int32{2, 4}},
		{Len: 3, V: [traineddata.MaxCodeLen]int32{5, 6, 7}},
		{}, // an empty code adds nothing
	}}
	tb := newBeamTables(rc)
	at := func(m map[codeKey][]int32, v ...int32) []int32 {
		k := codeKey{n: len(v)}
		copy(k.v[:], v)
		return m[k]
	}
	eq := func(a, b []int32) bool {
		if len(a) != len(b) {
			return false
		}
		for i := range a {
			if a[i] != b[i] {
				return false
			}
		}
		return true
	}
	if g := at(tb.final); !eq(g, []int32{1}) {
		t.Errorf("final[] = %v", g)
	}
	if g := at(tb.final, 2); !eq(g, []int32{3, 4}) {
		t.Errorf("final[2] = %v", g)
	}
	if g := at(tb.final, 5, 6); !eq(g, []int32{7}) {
		t.Errorf("final[5 6] = %v", g)
	}
	if g := at(tb.next); !eq(g, []int32{2, 5}) {
		t.Errorf("next[] = %v", g)
	}
	if g := at(tb.next, 5); !eq(g, []int32{6}) {
		t.Errorf("next[5] = %v", g)
	}
	if g := at(tb.next, 2); g != nil {
		t.Errorf("next[2] = %v", g)
	}
}

func TestBeamTablesDeduplicate(t *testing.T) {
	// two ids with one code: the final table lists it once.
	rc := &traineddata.Recoder{Encoder: []traineddata.Code{
		{Len: 2, V: [traineddata.MaxCodeLen]int32{2, 3}},
		{Len: 2, V: [traineddata.MaxCodeLen]int32{2, 3}},
		{Len: 2, V: [traineddata.MaxCodeLen]int32{2, 4}},
	}}
	tb := newBeamTables(rc)
	k := codeKey{n: 1}
	k.v[0] = 2
	if g := tb.final[k]; len(g) != 2 {
		t.Errorf("final[2] = %v, want 3 and 4 once each", g)
	}
	if g := tb.next[codeKey{}]; len(g) != 1 {
		t.Errorf("next[] = %v", g)
	}
}

func TestPushHeapMergesSameHypothesis(t *testing.T) {
	b := &beamSearch{nullChar: 0, rc: &traineddata.Recoder{CodeRange: 8}}
	h := &newBeamStep().beams[beamIndex(ncAnything, 0)]
	b.pushHeapIfBetter(5, 3, 3, false, -2, nil, h)
	b.pushHeapIfBetter(5, 3, 3, false, -1, nil, h) // the same hypothesis, better
	if h.size() != 1 || h.a[0].score != -1 {
		t.Fatalf("better duplicate: size %d", h.size())
	}
	b.pushHeapIfBetter(5, 3, 3, false, -4, nil, h) // the same, worse: dropped
	if h.size() != 1 || h.a[0].score != -1 {
		t.Fatalf("worse duplicate: size %d score %v", h.size(), h.a[0].score)
	}
	b.pushHeapIfBetter(5, 4, 4, false, -3, nil, h) // another code
	if h.size() != 2 {
		t.Fatalf("other code: size %d", h.size())
	}
}

func TestContinueContextShortChain(t *testing.T) {
	rc := &traineddata.Recoder{CodeRange: 8}
	b := &beamSearch{nullChar: 0, rc: rc, tables: newBeamTables(rc)}
	b.flags = make([]uint8, 8)
	step := newBeamStep()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("a chain shorter than the context length panicked: %v", r)
		}
	}()
	// a length-1 context whose history holds only a repeat
	b.continueContext(&node{code: 1, dup: true}, beamIndex(ncAnything, 1), make([]float32, 8), tnTop2, step)
	for i := range step.beams {
		if step.beams[i].size() != 0 {
			t.Errorf("beam %d holds %d nodes", i, step.beams[i].size())
		}
	}
}

func TestRecognizeBeamRefusesBadImage(t *testing.T) {
	r := loadRecognizer(t)
	_, err := r.RecognizeBeam(image.NewGray(image.Rect(0, 0, 0, 0)))
	if err == nil || errors.Is(err, ErrBeam) {
		t.Errorf("an empty image must fail in the forward pass, got %v", err)
	}
}

func TestProbToCertainty(t *testing.T) {
	if probToCertainty(0) != beamMinCertainty || probToCertainty(minProb) != beamMinCertainty {
		t.Error("the floor is not kMinCertainty")
	}
	if c := probToCertainty(1); c != 0 {
		t.Errorf("log 1 = %v", c)
	}
	if c := probToCertainty(0.5); c > -0.69 || c < -0.70 {
		t.Errorf("log 0.5 = %v", c)
	}
}

func TestDecodeBeamRefusals(t *testing.T) {
	r := loadRecognizer(t)
	classes := r.model.Recoder.CodeRange
	ok := &Output{Steps: 2, Classes: classes, P: make([]float32, 2*classes)}
	nan := &Output{Steps: 1, Classes: classes, P: make([]float32, classes)}
	nan.P[0] = float32(math.NaN())
	for name, tc := range map[string]struct {
		o     *Output
		steps int
	}{
		"nil":          {nil, 0},
		"short P":      {&Output{Steps: 2, Classes: classes, P: make([]float32, classes)}, 0},
		"no classes":   {&Output{Steps: 1, Classes: 0}, 0},
		"too few":      {&Output{Steps: 1, Classes: 1, P: []float32{0}}, 0},
		"too long":     {ok, 1},
		"not a number": {nan, 0},
	} {
		if _, err := r.DecodeBeam(tc.o, tc.steps); !errors.Is(err, ErrBeam) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if l, err := r.DecodeBeam(&Output{Classes: classes}, 0); err != nil || len(l.Chars) != 0 {
		t.Errorf("empty output: %v %v", l, err)
	}
	// All-zero probabilities decode to nothing and do not panic.
	if l, err := r.DecodeBeam(ok, 0); err != nil || l.Text() != "" {
		t.Errorf("zero output: %v %v", l, err)
	}
}
