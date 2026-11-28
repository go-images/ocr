// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"image"
	"runtime"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

// lineModel is Series[Input of height h, Softmax 1->2 with zero weights].
func lineModel(h int32) *traineddata.Model {
	fc := &traineddata.Node{Type: traineddata.NTSoftmax, Ni: 1, No: 2,
		W: &traineddata.Weights{Rows: 2, Cols: 2, F: make([]float32, 4)}}
	m := modelOf(seriesOf(inNode(h), fc))
	m.Unicharset = &traineddata.Unicharset{Unichar: []string{" ", "a"}, Normed: []string{" ", "a"}}
	m.Recoder = traineddata.PassThroughRecoder(2)
	return m
}

// allocated is the bytes the Go heap handed out while f ran.
func allocated(f func()) uint64 {
	var a, b runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&a)
	f()
	runtime.ReadMemStats(&b)
	return b.TotalAlloc - a.TotalAlloc
}

// Finding 1: the width a scaled line would have is refused before the scaled
// image is allocated.
func TestRecognizeRefusesScaledWidthBeforeAllocating(t *testing.T) {
	r, err := New(lineModel(36))
	if err != nil {
		t.Fatal(err)
	}
	// 65536x1 is within MaxImageWidth, and scaled to 36 rows it is 36 times wider.
	img := image.NewGray(image.Rect(0, 0, MaxImageWidth, 1))
	var rerr error
	if n := allocated(func() { _, rerr = r.Recognize(img) }); n > 1<<20 {
		t.Errorf("Recognize allocated %d bytes before refusing", n)
	}
	wantIs(t, "scaled width", rerr, ErrImage)
	// The source may be any image type, and any origin.
	_, rerr = r.Recognize(image.NewRGBA(image.Rect(5, 7, 5+MaxImageWidth, 8)))
	wantIs(t, "scaled width of an RGBA", rerr, ErrImage)
}

func TestRecognizeScaledWidthBound(t *testing.T) {
	r, err := New(lineModel(1))
	if err != nil {
		t.Fatal(err)
	}
	// Scaling to height 1 halves a 2-row image: the widest accepted is
	// 2*MaxImageWidth, one pixel more is MaxImageWidth+1 after rounding.
	if _, err = r.Recognize(image.NewGray(image.Rect(0, 0, 2*MaxImageWidth, 2))); err != nil {
		t.Errorf("exactly MaxImageWidth after scaling: %v", err)
	}
	_, err = r.Recognize(image.NewGray(image.Rect(0, 0, 2*MaxImageWidth+2, 2)))
	wantIs(t, "one past", err, ErrImage)
	if got := scaledWidth(1, 1000, 1); got != 1 {
		t.Errorf("scaledWidth(1,1000,1) = %d, want 1", got)
	}
	if got := scaledWidth(3, 2, 1); got != 2 { // 1.5 rounds up
		t.Errorf("scaledWidth(3,2,1) = %d, want 2", got)
	}
}

// Finding 4: the layers must end in the model's output count.
func TestOutputDepthMustMatchTheModel(t *testing.T) {
	m := lineModel(8)
	m.Net.No = 5
	_, err := New(m)
	wantIs(t, "New", err, ErrShape)
	// Forward checks again, for a Recognizer that did not come from New.
	good := lineModel(8)
	rec, err := New(good)
	if err != nil {
		t.Fatal(err)
	}
	rec.model = m
	o, err := rec.Forward(image.NewGray(image.Rect(0, 0, 4, 8)))
	if o != nil {
		t.Error("output with the wrong class count")
	}
	wantIs(t, "Forward", err, ErrShape)
}

// The review's trigger: a layer with no outputs behind a trailing header that
// claims 5. Parse refuses the model (traineddata's TestReviewModelsAreRefused);
// a Recognizer that does see one still refuses it instead of panicking.
func TestZeroClassNetworkIsRefused(t *testing.T) {
	zero := &traineddata.Node{Type: traineddata.NTSoftmax, Ni: 1, No: 0, W: &traineddata.Weights{Rows: 0, Cols: 2}}
	last := &traineddata.Node{Type: traineddata.NTInput, Ni: 0, No: 5}
	m := modelOf(seriesOf(inNode(1), zero, last))
	m.Net.No = 5
	m.Unicharset = &traineddata.Unicharset{Unichar: []string{" "}, Normed: []string{" "}}
	m.Recoder = traineddata.PassThroughRecoder(1)
	_, err := New(m)
	wantIs(t, "zero outputs", err, ErrShape)
}

// Finding 5: cost and memory budgets.
func TestCostSpend(t *testing.T) {
	var c cost
	if err := c.spend(MaxWork, MaxTotalElems); err != nil {
		t.Errorf("exactly the budget: %v", err)
	}
	wantIs(t, "one operation over", c.spend(1, 0), ErrTooLarge)
	c = cost{}
	wantIs(t, "one element over", c.spend(0, MaxTotalElems+1), ErrTooLarge)
	c = cost{}
	wantIs(t, "work over", c.spend(MaxWork+1, 0), ErrTooLarge)
	c = cost{}
	if err := c.spend(MaxWork/2, MaxTotalElems/2); err != nil {
		t.Fatal(err)
	}
	if err := c.spend(MaxWork/2, MaxTotalElems/2); err != nil {
		t.Errorf("two halves: %v", err)
	}
	if mul(1<<40, 1<<40) < MaxWork || mul(0, 5) != 0 || mul(3, 4) != 12 {
		t.Error("mul")
	}
}

// heavyLSTM is an LSTM layer whose cost at the widest line exceeds MaxWork,
// described by its shape alone: nothing reads its weights before the refusal.
func heavyLSTM() *traineddata.Node {
	const ns = 4096
	g := &traineddata.Weights{Rows: ns, Cols: ns + 2}
	n := &traineddata.Node{Type: traineddata.NTLSTM, Ni: 1, No: ns, NS: ns, NA: ns + 1}
	for i := range n.Gates {
		n.Gates[i] = g
	}
	return n
}

func TestNewRefusesAnImpossibleBudget(t *testing.T) {
	m := modelOf(seriesOf(inNode(1), heavyLSTM()))
	m.Unicharset = &traineddata.Unicharset{Unichar: []string{" "}, Normed: []string{" "}}
	m.Recoder = traineddata.PassThroughRecoder(1)
	_, err := New(m)
	wantIs(t, "work", err, ErrTooLarge)
}

func TestForwardRefusesTheBudgetBeforeAllocating(t *testing.T) {
	m := modelOf(seriesOf(inNode(1), heavyLSTM()))
	net, err := build(m.Net)
	if err != nil {
		t.Fatal(err)
	}
	r := &Recognizer{model: m, net: net} // not from New, which refuses it
	var ferr error
	n := allocated(func() { _, ferr = r.Forward(image.NewGray(image.Rect(0, 0, MaxImageWidth, 1))) })
	wantIs(t, "Forward", ferr, ErrTooLarge)
	if n > 1<<20 {
		t.Errorf("Forward allocated %d bytes before refusing", n)
	}
}

// Layers that each fit, whose outputs together do not: the total of the
// elements is bounded, a tensor at a time is not enough.
func TestTotalElementsBudget(t *testing.T) {
	conv := func() *traineddata.Node {
		return &traineddata.Node{Type: traineddata.NTConvolve, Ni: 1, No: 1}
	}
	// Height 4096 makes the widest line 4096 x 65536 = 2^28 elements: each
	// convolution of half sizes 0 produces that many, and the budget is two.
	two := modelOf(seriesOf(inNode(4096), conv(), conv()))
	two.Unicharset = &traineddata.Unicharset{Unichar: []string{" "}, Normed: []string{" "}}
	two.Recoder = traineddata.PassThroughRecoder(1)
	if _, err := New(two); err != nil {
		t.Errorf("two layers at the budget: %v", err)
	}
	three := modelOf(seriesOf(inNode(4096), conv(), conv(), conv()))
	_, err := New(three)
	wantIs(t, "three layers over the budget", err, ErrTooLarge)
}

// A real model stays well inside the budget at the widest line.
func TestRealModelCostHeadroom(t *testing.T) {
	r := loadRecognizer(t)
	var c cost
	if _, err := planOf(r.net, extent{r.InputHeight(), MaxImageWidth, 1}, &c); err != nil {
		t.Fatal(err)
	}
	t.Logf("tessdata_fast eng at width %d: %d operations (budget %d), %d elements (budget %d)", MaxImageWidth, c.work, int64(MaxWork), c.elems, int64(MaxTotalElems))
	if c.work > MaxWork/4 || c.elems > MaxTotalElems/4 {
		t.Errorf("less than 4x headroom: %+v", c)
	}
}

func TestPlanRefusals(t *testing.T) {
	var c cost
	for name, l := range map[string]layer{
		"convolve":  &convolveL{ni: 2},
		"maxpool":   &maxpoolL{xs: 1, ys: 1, ni: 2},
		"reconfig":  &reconfigL{xs: 1, ys: 1, ni: 2},
		"fc":        &fcL{ni: 2},
		"lstm":      &lstmL{ni: 2},
		"reversed":  &reversedL{kind: traineddata.NTXReversed, child: &convolveL{ni: 2}},
		"transpose": &reversedL{kind: traineddata.NTXYTranspose, child: &convolveL{ni: 2}},
		"series":    seriesL{&convolveL{ni: 2}},
		"parallel":  parallelL{&convolveL{ni: 2}},
	} {
		_, err := planOf(l, extent{2, 2, 1}, &c)
		wantIs(t, name+" with the wrong depth", err, ErrShape)
	}
	_, err := planOf(fixedL{}, extent{1, 1, 1}, &c)
	wantIs(t, "a layer without a plan", err, ErrUnsupported)
	// Parallel outputs that do not line up.
	_, err = planOf(parallelL{identityL{}, &maxpoolL{xs: 2, ys: 2, ni: 1}}, extent{4, 4, 1}, &c)
	wantIs(t, "parallel shapes", err, ErrShape)
	// A transpose swaps the axes before the child sees them, and back after.
	o, err := planOf(&reversedL{kind: traineddata.NTXYTranspose, child: &maxpoolL{xs: 1, ys: 2, ni: 1}}, extent{6, 4, 1}, &c)
	if err != nil || o != (extent{6, 2, 1}) {
		t.Errorf("transpose plan: %+v %v", o, err)
	}
}
