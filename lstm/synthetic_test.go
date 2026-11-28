// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"errors"
	"image"
	"math"
	"math/rand"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

// qweights builds a random float matrix and its int8 quantisation.
func qweights(rg *rand.Rand, rows, cols int, intMode bool) *traineddata.Weights {
	w := &traineddata.Weights{Rows: rows, Cols: cols}
	f := make([]float32, rows*cols)
	for i := range f {
		f[i] = float32(rg.NormFloat64() * 0.4)
	}
	if !intMode {
		w.F = f
		return w
	}
	w.Int = true
	w.I8 = make([]int8, len(f))
	w.Scales = make([]float32, rows)
	for r := 0; r < rows; r++ {
		var mx float32
		for c := 0; c < cols; c++ {
			mx = max(mx, float32(math.Abs(float64(f[r*cols+c]))))
		}
		stored := mx / 127
		// The float value of w is i8*stored; Scales holds stored/127 as the
		// parser does.
		w.Scales[r] = stored / 127
		for c := 0; c < cols; c++ {
			w.I8[r*cols+c] = int8(intCastRounded(f[r*cols+c] / stored))
		}
	}
	return w
}

// netFor builds Series{Input, Convolve, Tanh, Maxpool, XYTranspose{SummLSTM},
// LSTM, Softmax}. Both modes share the random stream, so the int network is
// the quantisation of the float one.
func netFor(intMode bool, seed int64) *traineddata.Model {
	rg := rand.New(rand.NewSource(seed))
	const h, ns1, ns2, classes = 8, 6, 5, 7
	in := &traineddata.Node{Type: traineddata.NTInput, Ni: 1, No: 1, Shape: traineddata.StaticShape{Batch: 1, Height: h, Depth: 1}}
	conv := &traineddata.Node{Type: traineddata.NTConvolve, HalfX: 1, HalfY: 1, Ni: 1, No: 9}
	fc := &traineddata.Node{Type: traineddata.NTTanh, Ni: 9, No: 4, W: qweights(rg, 4, 10, intMode)}
	mp := &traineddata.Node{Type: traineddata.NTMaxpool, XScale: 2, YScale: 2, Ni: 4, No: 4}
	lstm := func(typ traineddata.NetType, ni, ns int) *traineddata.Node {
		n := &traineddata.Node{Type: typ, Ni: ni, No: ns, NS: ns, NA: ni + ns}
		for g := 0; g < 4; g++ {
			n.Gates[g] = qweights(rg, ns, ni+ns+1, intMode)
		}
		return n
	}
	// The input is 8 high: 8/2 = 4 rows after the pool, summarised to 1 row
	// by the transposed summarising LSTM.
	summ := &traineddata.Node{Type: traineddata.NTXYTranspose, Ni: 4, No: ns1, Children: []*traineddata.Node{lstm(traineddata.NTLSTMSummary, 4, ns1)}}
	l2 := lstm(traineddata.NTLSTM, ns1, ns2)
	sm := &traineddata.Node{Type: traineddata.NTSoftmax, Ni: ns2, No: classes, W: qweights(rg, classes, ns2+1, intMode)}
	net := &traineddata.Node{Type: traineddata.NTSeries, Ni: 1, No: classes, Children: []*traineddata.Node{in, conv, fc, mp, summ, l2, sm}}
	uc := &traineddata.Unicharset{}
	for i := 0; i < classes; i++ {
		uc.Unichar = append(uc.Unichar, string(rune('a'+i)))
		uc.Normed = append(uc.Normed, string(rune('a'+i)))
	}
	uc.Unichar[0], uc.Normed[0] = " ", " "
	return &traineddata.Model{Net: net, Unicharset: uc, Recoder: traineddata.PassThroughRecoder(classes), NullChar: classes - 1, SampleIteration: 3}
}

func testImage(w, h int, seed int64) *image.Gray {
	rg := rand.New(rand.NewSource(seed))
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i := range g.Pix {
		g.Pix[i] = uint8(rg.Intn(256))
	}
	return g
}

func TestSyntheticForward(t *testing.T) {
	for _, intMode := range []bool{false, true} {
		r, err := New(netFor(intMode, 1))
		if err != nil {
			t.Fatal(err)
		}
		o, err := r.Forward(testImage(40, 8, 2))
		if err != nil {
			t.Fatal(err)
		}
		// 40 wide pooled by 2 -> 20 steps; the summarising LSTM collapses
		// the transposed width, the second LSTM runs over the 20 columns.
		if o.Steps != 20 || o.Classes != 7 {
			t.Fatalf("int=%v: output %dx%d", intMode, o.Steps, o.Classes)
		}
		for s := 0; s < o.Steps; s++ {
			var sum float32
			for _, p := range o.Row(s) {
				if p < 0 || p > 1 {
					t.Fatalf("probability %g", p)
				}
				sum += p
			}
			if math.Abs(float64(sum)-1) > 1e-5 {
				t.Fatalf("row %d sums to %g", s, sum)
			}
		}
		o2, _ := r.Forward(testImage(40, 8, 2))
		for i := range o.P {
			if o.P[i] != o2.P[i] {
				t.Fatal("two runs differ")
			}
		}
		_ = r.Decode(o)
	}
}

// The int8 network is the quantisation of the float one: outputs must agree
// within the quantisation error of a few layers.
func TestSyntheticIntVsFloat(t *testing.T) {
	rf, _ := New(netFor(false, 7))
	ri, _ := New(netFor(true, 7))
	img := testImage(60, 8, 9)
	of, err := rf.Forward(img)
	if err != nil {
		t.Fatal(err)
	}
	oi, err := ri.Forward(img)
	if err != nil {
		t.Fatal(err)
	}
	var worst float64
	for i := range of.P {
		worst = max(worst, math.Abs(float64(of.P[i]-oi.P[i])))
	}
	t.Logf("max |int8 - float| = %.4f over %d values", worst, len(of.P))
	if worst > 0.25 {
		t.Fatalf("int8 path diverges from float: %g", worst)
	}
}

func TestRefusals(t *testing.T) {
	m := netFor(false, 1)
	r, _ := New(m)
	if _, err := r.Forward(image.NewGray(image.Rect(0, 0, 10, 9))); !errors.Is(err, ErrImage) {
		t.Errorf("wrong height: %v", err)
	}
	if _, err := r.Forward(image.NewGray(image.Rect(0, 0, MaxImageWidth+1, 8))); !errors.Is(err, ErrImage) {
		t.Errorf("too wide: %v", err)
	}
	m.Net.Children[1] = &traineddata.Node{Type: traineddata.NTTensorFlow}
	if _, err := New(m); !errors.Is(err, ErrUnsupported) {
		t.Errorf("unsupported layer: %v", err)
	}
}

func TestComputeBlackWhite(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 8, 4))
	for y := 0; y < 4; y++ {
		for x := 0; x < 8; x++ {
			g.Pix[y*g.Stride+x] = []uint8{255, 10, 255, 255, 20, 255, 255, 255}[x]
		}
	}
	black, contrast := computeBlackWhite(g)
	if black < 9 || black > 21 || contrast <= 0 {
		t.Fatalf("black=%g contrast=%g", black, contrast)
	}
	// A flat image has no extrema: defaults 0/255.
	flat := image.NewGray(image.Rect(0, 0, 8, 4))
	if b, c := computeBlackWhite(flat); b != 0 || c != 127.5 {
		t.Fatalf("flat: black=%g contrast=%g", b, c)
	}
}

func TestLUTs(t *testing.T) {
	if tanh(0) != 0 || logistic(0) != 0.5 || tanh(20) != 1 || tanh(-20) != -1 {
		t.Fatal("LUT endpoints")
	}
	for _, x := range []float32{-3.7, -0.2, 0.01, 1.3, 2.9} {
		if d := math.Abs(float64(tanh(x)) - math.Tanh(float64(x))); d > 1e-4 {
			t.Errorf("tanh(%g) off by %g", x, d)
		}
		if d := math.Abs(float64(logistic(x)) - 1/(1+math.Exp(-float64(x)))); d > 1e-4 {
			t.Errorf("logistic(%g) off by %g", x, d)
		}
	}
	r := tRand{seed: 1}
	if r.intRand() < 0 {
		t.Error("IntRand negative")
	}
	if intCastRounded(-2.5) != -3 || intCastRounded(2.5) != 3 {
		t.Error("rounding is half away from zero")
	}
}
