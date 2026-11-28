// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"errors"
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

// guard runs f and reports a panic as a failure of the named case: a refusal
// that is skipped usually shows up as a crash further on, and a crash must read
// as "the guard is missing", not abort the suite.
func guard(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: panicked: %v", name, r)
		}
	}()
	f()
}

func wantIs(t *testing.T, name string, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Errorf("%s: got %v, want %v", name, err, want)
	}
}

type nt = traineddata.NetType

func inNode(h int32) *traineddata.Node {
	return &traineddata.Node{Type: traineddata.NTInput, Ni: 1, No: 1, Shape: traineddata.StaticShape{Batch: 1, Height: h, Depth: 1}}
}

// seriesOf is a Series whose outputs are its last child's, as the parser sets them.
func seriesOf(kids ...*traineddata.Node) *traineddata.Node {
	n := &traineddata.Node{Type: traineddata.NTSeries, Children: kids}
	if len(kids) > 0 {
		n.Ni, n.No = kids[0].Ni, kids[len(kids)-1].No
	}
	return n
}

func modelOf(n *traineddata.Node) *traineddata.Model { return &traineddata.Model{Net: n} }

// fixedL returns a prepared tensor; failL fails.
type fixedL struct{ t *tensor }

func (f fixedL) forward(*tensor, *tRand) (*tensor, error) { return f.t, nil }

var errFail = errors.New("child failed")

type failL struct{}

func (failL) forward(*tensor, *tRand) (*tensor, error) { return nil, errFail }

func (failL) plan(in extent, _ *cost) (extent, error) { return in, nil }

func TestCheckShape(t *testing.T) {
	for _, c := range []struct {
		h, w, d int
		want    error
	}{
		{-1, 1, 1, ErrShape}, {1, -1, 1, ErrShape}, {1, 1, -1, ErrShape},
		{0, 0, 0, nil}, {0, 5, 5, nil},
		{1 << 14, 1 << 14, 1, nil},           // exactly MaxTensorElems
		{1 << 28, 1, 1, nil},                 // the same, another way
		{1<<14 + 1, 1 << 14, 1, ErrTooLarge}, // one past
		{1, 1, 1<<28 + 1, ErrTooLarge},
		{1 << 14, 1 << 14, 2, ErrTooLarge},
	} {
		err := checkShape(c.h, c.w, c.d)
		if c.want == nil {
			if err != nil {
				t.Errorf("checkShape(%d,%d,%d): %v", c.h, c.w, c.d, err)
			}
			continue
		}
		wantIs(t, "checkShape", err, c.want)
	}
}

func TestNewTensor(t *testing.T) {
	guard(t, "newTensor", func() {
		if x, err := newTensor(-1, 1, 1, false); x != nil || !errors.Is(err, ErrShape) {
			t.Errorf("negative: %v %v", x, err)
		}
		if x, err := newTensor(1, 1, 1<<28+1, true); x != nil || !errors.Is(err, ErrTooLarge) {
			t.Errorf("too large: %v %v", x, err)
		}
		f, err := newTensor(2, 3, 4, false)
		if err != nil || len(f.f) != 24 || f.i != nil || f.steps() != 6 || len(f.fs(5)) != 4 {
			t.Errorf("float tensor: %+v %v", f, err)
		}
		i, err := newTensor(2, 3, 4, true)
		if err != nil || len(i.i) != 24 || i.f != nil || len(i.is(5)) != 4 {
			t.Errorf("int tensor: %+v %v", i, err)
		}
	})
}

func TestTensorConversions(t *testing.T) {
	f := &tensor{h: 1, w: 2, d: 1, f: []float32{0.5, -1}}
	guard(t, "conversions", func() { checkConversions(t, f) })
}

func checkConversions(t *testing.T, f *tensor) {
	if f.toFloat() != f {
		t.Error("toFloat of a float tensor copied it")
	}
	i := f.toInt()
	if !i.isInt || i.i[0] != 64 || i.i[1] != -127 || i.h != 1 || i.w != 2 || i.d != 1 {
		t.Errorf("toInt: %+v", i)
	}
	if i.toInt() != i {
		t.Error("toInt of an int tensor copied it")
	}
	g := i.toFloat()
	if g.isInt || g.f[0] != 64.0/127 || g.f[1] != -1 {
		t.Errorf("toFloat: %+v", g)
	}
}

func TestTensorRandomize(t *testing.T) {
	guard(t, "randomize", func() {
		it := alloc(1, 1, 5, true)
		a, b := &tRand{seed: 7}, &tRand{seed: 7}
		it.randomize(0, 1, 3, a)
		for k := 1; k < 4; k++ {
			if want := int8(intCastRoundedD(b.signedRand(127))); it.i[k] != want {
				t.Errorf("int feature %d: %d, want %d", k, it.i[k], want)
			}
		}
		if it.i[0] != 0 || it.i[4] != 0 {
			t.Errorf("randomize wrote outside its range: %v", it.i)
		}
		ft := alloc(1, 1, 5, false)
		a, b = &tRand{seed: 7}, &tRand{seed: 7}
		ft.randomize(0, 1, 3, a)
		for k := 1; k < 4; k++ {
			if want := float32(b.signedRand(1)); ft.f[k] != want {
				t.Errorf("float feature %d: %g, want %g", k, ft.f[k], want)
			}
		}
	})
}

func TestTensorReversals(t *testing.T) {
	for _, isInt := range []bool{false, true} {
		x := alloc(2, 3, 2, isInt)
		for s := 0; s < 6; s++ {
			for k := 0; k < 2; k++ {
				if isInt {
					x.is(s)[k] = int8(10*s + k)
				} else {
					x.fs(s)[k] = float32(10*s + k)
				}
			}
		}
		val := func(o *tensor, s, k int) int {
			if o.isInt != isInt {
				t.Fatal("element type changed")
			}
			if isInt {
				return int(o.is(s)[k])
			}
			return int(o.fs(s)[k])
		}
		rx, ry, tr := x.reverseX(), x.reverseY(), x.transposeXY()
		if tr.h != 3 || tr.w != 2 || rx.h != 2 || ry.w != 3 {
			t.Fatal("shapes")
		}
		for y := 0; y < 2; y++ {
			for xx := 0; xx < 3; xx++ {
				for k := 0; k < 2; k++ {
					if val(rx, y*3+xx, k) != val(x, y*3+2-xx, k) {
						t.Errorf("reverseX (%d,%d,%d)", y, xx, k)
					}
					if val(ry, y*3+xx, k) != val(x, (1-y)*3+xx, k) {
						t.Errorf("reverseY (%d,%d,%d)", y, xx, k)
					}
					if val(tr, xx*2+y, k) != val(x, y*3+xx, k) {
						t.Errorf("transposeXY (%d,%d,%d)", y, xx, k)
					}
				}
			}
		}
	}
}

func TestNewRefusals(t *testing.T) {
	guard(t, "New", func() {
		_, err := New(nil)
		wantIs(t, "nil model", err, ErrUnsupported)
		_, err = New(&traineddata.Model{})
		wantIs(t, "nil net", err, ErrUnsupported)
		_, err = New(modelOf(seriesOf(&traineddata.Node{Type: traineddata.NTConvolve, Ni: 1, Shape: traineddata.StaticShape{Batch: 1, Height: 8, Depth: 1}})))
		wantIs(t, "no input layer", err, ErrUnsupported)
		d := inNode(8)
		d.Shape.Depth = 2
		_, err = New(modelOf(seriesOf(d)))
		wantIs(t, "depth 2", err, ErrUnsupported)
		d.Shape.Depth = 0
		_, err = New(modelOf(seriesOf(d)))
		wantIs(t, "depth 0", err, ErrUnsupported)
		for _, h := range []int32{0, -1, MaxImageHeight + 1} {
			_, err = New(modelOf(seriesOf(inNode(h))))
			wantIs(t, "height", err, ErrUnsupported)
		}
		for _, h := range []int32{1, 8, MaxImageHeight} {
			r, err := New(modelOf(seriesOf(inNode(h))))
			if err != nil || r.InputHeight() != int(h) {
				t.Errorf("height %d refused: %v", h, err)
			}
		}
		// A bare Input is a network.
		if _, err := New(modelOf(inNode(8))); err != nil {
			t.Errorf("bare input: %v", err)
		}
		// An empty plumbing layer is not an input.
		_, err = New(modelOf(seriesOf()))
		wantIs(t, "empty series", err, ErrUnsupported)
	})
}

func TestBuildRefusals(t *testing.T) {
	bad := &traineddata.Node{Type: traineddata.NTTensorFlow}
	conv := &traineddata.Node{Type: traineddata.NTConvolve, Ni: 1, No: 1}
	guard(t, "build", func() {
		for name, n := range map[string]*traineddata.Node{
			"series child":      seriesOf(inNode(8), bad),
			"parallel child":    {Type: traineddata.NTParallel, Children: []*traineddata.Node{conv, bad}},
			"parallel no child": {Type: traineddata.NTParallel},
			"parRL no child":    {Type: traineddata.NTParRLLSTM},
			"reversed child":    {Type: traineddata.NTXReversed, Children: []*traineddata.Node{bad}},
			"reversed no child": {Type: traineddata.NTYReversed},
			"transpose 2 child": {Type: traineddata.NTXYTranspose, Children: []*traineddata.Node{conv, conv}},
			"2-D lstm":          {Type: traineddata.NTLSTM, Is2D: true},
			"2-D summary":       {Type: traineddata.NTLSTMSummary, Is2D: true},
			"unsupported type":  bad,
			"maxpool xs 0":      {Type: traineddata.NTMaxpool, XScale: 0, YScale: 1},
			"maxpool ys 0":      {Type: traineddata.NTMaxpool, XScale: 1, YScale: 0},
			"reconfig xs 0":     {Type: traineddata.NTReconfig, XScale: 0, YScale: 1},
			"reconfig ys -1":    {Type: traineddata.NTReconfig, XScale: 1, YScale: -1},
		} {
			_, err := build(n)
			wantIs(t, name, err, ErrUnsupported)
		}
		for name, n := range map[string]*traineddata.Node{
			"maxpool 1x1": {Type: traineddata.NTMaxpool, XScale: 1, YScale: 1, Ni: 1},
			"reconfig":    {Type: traineddata.NTReconfig, XScale: 2, YScale: 1, Ni: 1},
			"parallel":    {Type: traineddata.NTParallel, Children: []*traineddata.Node{conv}},
			"reversed":    {Type: traineddata.NTXReversed, Children: []*traineddata.Node{conv}},
		} {
			if _, err := build(n); err != nil {
				t.Errorf("%s: %v", name, err)
			}
		}
	})
}

func TestLayerDepthMismatch(t *testing.T) {
	in := alloc(1, 2, 1, false)
	guard(t, "depth", func() {
		for name, l := range map[string]layer{
			"convolve": &convolveL{ni: 2},
			"maxpool":  &maxpoolL{xs: 1, ys: 1, ni: 2},
			"reconfig": &reconfigL{xs: 1, ys: 1, ni: 2},
			"fc":       &fcL{ni: 2, m: matrix{w: &traineddata.Weights{}}},
			"lstm":     &lstmL{ni: 2},
		} {
			out, err := l.forward(in, &tRand{})
			if out != nil {
				t.Errorf("%s: produced output", name)
			}
			wantIs(t, name, err, ErrShape)
		}
	})
}

func TestLayerOutputTooLarge(t *testing.T) {
	in := alloc(1, 1, 1, false)
	w := &traineddata.Weights{}
	guard(t, "too large", func() {
		for name, l := range map[string]layer{
			"convolve": &convolveL{hx: 9000, hy: 9000, ni: 1}, // (2*9000+1)^2 > 2^28
			"fc":       &fcL{ni: 1, no: 1<<28 + 1, typ: traineddata.NTTanh, m: matrix{w: w}},
			"lstm": &lstmL{ni: 1, ns: 1<<28 + 1, gates: [gateCount]matrix{
				{w: w}, {w: w}, {w: w}, {w: w}}},
		} {
			out, err := l.forward(in, &tRand{})
			if out != nil {
				t.Errorf("%s: produced output", name)
			}
			wantIs(t, name, err, ErrTooLarge)
		}
		// Two children that each fit but do not together.
		big := func() fixedL { return fixedL{&tensor{h: 1, w: 1, d: 1 << 28, isInt: true}} }
		out, err := parallelL{big(), big()}.forward(in, &tRand{})
		if out != nil {
			t.Error("parallel: produced output")
		}
		wantIs(t, "parallel", err, ErrTooLarge)
	})
}

func TestLayerErrorsPropagate(t *testing.T) {
	in := alloc(1, 1, 1, false)
	guard(t, "propagate", func() {
		for name, l := range map[string]layer{
			"series":    seriesL{identityL{}, failL{}, identityL{}},
			"parallel":  parallelL{fixedL{in}, failL{}},
			"reversed":  &reversedL{kind: traineddata.NTXReversed, child: failL{}},
			"transpose": &reversedL{kind: traineddata.NTXYTranspose, child: failL{}},
		} {
			out, err := l.forward(in, &tRand{})
			if out != nil || !errors.Is(err, errFail) {
				t.Errorf("%s: %v %v", name, out, err)
			}
		}
	})
}

func TestParallelShapes(t *testing.T) {
	mk := func(h, w, d int, isInt bool) fixedL { return fixedL{&tensor{h: h, w: w, d: d, isInt: isInt}} }
	in := alloc(1, 1, 1, false)
	guard(t, "parallel", func() {
		for name, p := range map[string]parallelL{
			"height": {mk(1, 2, 1, true), mk(2, 2, 1, true)},
			"width":  {mk(1, 2, 1, true), mk(1, 3, 1, true)},
			"type":   {mk(1, 2, 1, true), mk(1, 2, 1, false)},
			"third":  {mk(1, 2, 1, true), mk(1, 2, 1, true), mk(1, 3, 1, true)},
		} {
			_, err := p.forward(in, &tRand{})
			wantIs(t, name, err, ErrShape)
		}
		// Features are concatenated step by step.
		a := &tensor{h: 1, w: 2, d: 1, f: []float32{1, 2}}
		b := &tensor{h: 1, w: 2, d: 2, f: []float32{10, 11, 20, 21}}
		out, err := parallelL{fixedL{a}, fixedL{b}}.forward(in, &tRand{})
		if err != nil || out.d != 3 || out.h != 1 || out.w != 2 {
			t.Fatalf("concat: %+v %v", out, err)
		}
		want := []float32{1, 10, 11, 2, 20, 21}
		for k, v := range want {
			if out.f[k] != v {
				t.Errorf("concat[%d] = %g, want %g", k, out.f[k], v)
			}
		}
	})
}

func TestLSTMMixedGates(t *testing.T) {
	f, i := &traineddata.Weights{}, &traineddata.Weights{Int: true}
	in := alloc(1, 1, 1, false)
	guard(t, "mixed", func() {
		for flip := 0; flip < gateCount; flip++ {
			var l lstmL
			l.ni, l.ns = 1, 1
			for g := range l.gates {
				l.gates[g].w = f
			}
			l.gates[flip].w = i
			l.isInt = flip != 0 // the layer is int when gate 0 is
			if flip == 0 {
				l.isInt = true
				for g := 1; g < gateCount; g++ {
					l.gates[g].w = f
				}
			}
			_, err := l.forward(in, &tRand{})
			wantIs(t, "gate flipped", err, ErrUnsupported)
		}
	})
}

func TestForwardRefusals(t *testing.T) {
	guard(t, "Forward", func() {
		// A layer that fails fails the forward pass.
		r := &Recognizer{model: modelOf(inNode(8)), net: seriesL{identityL{}, failL{}}}
		o, err := r.Forward(image.NewGray(image.Rect(0, 0, 4, 8)))
		if o != nil {
			t.Error("a failed pass produced output")
		}
		wantIs(t, "failing layer", err, errFail)
		// A layer whose depth does not match its input is refused before the pass.
		bad := &traineddata.Node{Type: traineddata.NTConvolve, Ni: 2, No: 2}
		_, err = New(modelOf(seriesOf(inNode(8), bad)))
		wantIs(t, "mismatched layer", err, ErrShape)

		// The output must be a single row.
		r, _ = New(modelOf(seriesOf(inNode(8))))
		o, err = r.Forward(image.NewGray(image.Rect(0, 0, 4, 8)))
		if o != nil {
			t.Error("an 8-row output was returned")
		}
		wantIs(t, "output height", err, ErrShape)

		// Image bounds.
		r, _ = New(modelOf(seriesOf(inNode(8))))
		for name, img := range map[string]*image.Gray{
			"zero width":  image.NewGray(image.Rect(0, 0, 0, 8)),
			"zero height": image.NewGray(image.Rect(0, 0, 4, 0)),
			"too wide":    {Rect: image.Rect(0, 0, MaxImageWidth+1, 8)},
			"wrong h":     image.NewGray(image.Rect(0, 0, 4, 9)),
			"wrong h low": image.NewGray(image.Rect(0, 0, 4, 7)),
		} {
			_, err := r.Forward(img)
			wantIs(t, name, err, ErrImage)
		}
		rt, _ := New(modelOf(seriesOf(inNode(MaxImageHeight))))
		_, err = rt.Forward(&image.Gray{Rect: image.Rect(0, 0, MaxImageWidth+1, MaxImageHeight)})
		wantIs(t, "too wide, tallest", err, ErrImage)
		_, err = rt.Forward(&image.Gray{Rect: image.Rect(0, 0, 0, MaxImageHeight)})
		wantIs(t, "zero wide, tallest", err, ErrImage)
		_, err = rt.Forward(&image.Gray{Rect: image.Rect(0, 0, 4, MaxImageHeight+1)})
		wantIs(t, "too tall", err, ErrImage)

		// A line whose tensor would pass 2^28 elements is refused before it is
		// allocated: no pixels are needed to be told so.
		rb, _ := New(modelOf(seriesOf(inNode(4097))))
		_, err = rb.Forward(&image.Gray{Rect: image.Rect(0, 0, MaxImageWidth, 4097)})
		wantIs(t, "tensor too large", err, ErrTooLarge)

		// Recognize hands the refusal on, with no text.
		s, err := r.Recognize(image.NewGray(image.Rect(0, 0, MaxImageWidth+1, 8)))
		if s != "" {
			t.Errorf("text %q from a refused line", s)
		}
		wantIs(t, "Recognize", err, ErrImage)
	})
}

func TestToGray(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 3, 2))
	if ToGray(g) != g {
		t.Error("a grey image at the origin was copied")
	}
	off := image.NewGray(image.Rect(2, 3, 5, 5))
	off.SetGray(2, 3, color.Gray{77})
	off.SetGray(4, 4, color.Gray{99})
	c := ToGray(off)
	if c == off || c.Bounds() != image.Rect(0, 0, 3, 2) || c.GrayAt(0, 0).Y != 77 || c.GrayAt(2, 1).Y != 99 {
		t.Errorf("offset grey image: %v %v", c.Bounds(), c.Pix)
	}
	rgba := image.NewRGBA(image.Rect(0, 0, 2, 1))
	rgba.Set(0, 0, color.RGBA{255, 255, 255, 255})
	rgba.Set(1, 0, color.RGBA{0, 0, 0, 255})
	c = ToGray(rgba)
	if c.Bounds() != image.Rect(0, 0, 2, 1) || c.GrayAt(0, 0).Y != 255 || c.GrayAt(1, 0).Y != 0 {
		t.Errorf("rgba: %v", c.Pix)
	}
}

func TestScaleToHeight(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 6, 4))
	if ScaleToHeight(g, 4) != g {
		t.Error("an image of the target height was copied")
	}
	for _, r := range []image.Rectangle{image.Rect(0, 0, 0, 5), image.Rect(0, 0, 5, 0), image.Rect(0, 0, 0, 0)} {
		e := image.NewGray(r)
		guard(t, "empty scale", func() {
			if ScaleToHeight(e, 8) != e {
				t.Errorf("empty image %v was scaled", r)
			}
		})
	}
	for _, h := range []int{2, 8} {
		o := ScaleToHeight(g, h)
		if o.Bounds().Dy() != h || o.Bounds().Dx() != 6*h/4 {
			t.Errorf("height %d: %v", h, o.Bounds())
		}
	}
	// A flat image stays flat, shrinking or enlarging.
	for i := range g.Pix {
		g.Pix[i] = 200
	}
	for _, h := range []int{2, 8} {
		for _, p := range ScaleToHeight(g, h).Pix {
			if p != 200 {
				t.Fatalf("height %d: pixel %d", h, p)
			}
		}
	}
	// A very thin image keeps one column.
	if o := ScaleToHeight(image.NewGray(image.Rect(0, 0, 1, 100)), 2); o.Bounds().Dx() != 1 {
		t.Errorf("thin: %v", o.Bounds())
	}
}

func TestFuncs(t *testing.T) {
	neg0 := float32(math.Copysign(0, -1))
	nan := float32(math.NaN())
	signbit := func(x float32) bool { return math.Signbit(float64(x)) }
	for _, c := range []struct {
		name     string
		f        func(float32) float32
		in, want float32
	}{
		{"relu -1", relu, -1, 0}, {"relu 0", relu, 0, 0}, {"relu 2", relu, 2, 2},
		{"clipF -1", clipF, -1, 0}, {"clipF 0.5", clipF, 0.5, 0.5}, {"clipF 1", clipF, 1, 1}, {"clipF 2", clipF, 2, 1},
		{"clipG -2", clipG, -2, -1}, {"clipG -1", clipG, -1, -1}, {"clipG -0.5", clipG, -0.5, -0.5},
		{"clipG 0.5", clipG, 0.5, 0.5}, {"clipG 1", clipG, 1, 1}, {"clipG 2", clipG, 2, 1},
	} {
		if got := c.f(c.in); got != c.want {
			t.Errorf("%s: %g, want %g", c.name, got, c.want)
		}
	}
	if signbit(relu(neg0)) || signbit(clipF(neg0)) {
		t.Error("a negative zero leaves relu or clipF as a negative zero")
	}
	for name, f := range map[string]func(float32) float32{"relu": relu, "clipF": clipF, "clipG": clipG} {
		if got := f(nan); got == got {
			t.Errorf("%s(NaN) = %g", name, got)
		}
	}

	// The tables stop at (tableSize-1)/scaleFactor; the last cell below it
	// still interpolates, the first at it saturates.
	const edge = float32((tableSize - 1) / scaleFactor)
	guard(t, "tables", func() {
		if tanh(edge) != 1 || logistic(edge) != 1 || tanh(100) != 1 || logistic(100) != 1 {
			t.Errorf("saturation: %g %g", tanh(edge), logistic(edge))
		}
		below := math.Nextafter32(edge, 0)
		if tanh(below) < 0.9999 || logistic(below) < 0.9999 {
			t.Errorf("last cell: %g %g", tanh(below), logistic(below))
		}
		if tanh(-edge) != -1 || logistic(-edge) != 0 {
			t.Errorf("negative saturation: %g %g", tanh(-edge), logistic(-edge))
		}
		for _, x := range []float32{0.25, 1, 3.3} {
			if tanh(-x) != -tanh(x) || logistic(-x) != 1-logistic(x) {
				t.Errorf("symmetry at %g", x)
			}
		}
		if signbit(tanh(0)) || signbit(tanh(neg0)) && tanh(neg0) != 0 {
			t.Error("tanh(0) has a sign")
		}
		if tanh(neg0) != 0 || logistic(neg0) != 0.5 || logistic(0) != 0.5 {
			t.Error("origin")
		}
	})

	guard(t, "softmax empty", func() {
		softmaxInPlace(nil) // no elements, no panic
		softmaxInPlace([]float32{})
	})
	v := []float32{1, 1}
	softmaxInPlace(v)
	if v[0] != 0.5 || v[1] != 0.5 {
		t.Errorf("softmax of equals: %v", v)
	}
	v = []float32{0, 1000}
	softmaxInPlace(v)
	if v[1] != 1 || v[0] != 0 && v[0] > 1e-30 {
		t.Errorf("softmax of a far maximum: %v", v)
	}

	for in, want := range map[float32]int{0: 0, 0.4: 0, -0.4: 0, 0.5: 1, -0.5: -1, 2.5: 3, -2.5: -3, 126.6: 127, -126.6: -127} {
		if got := intCastRounded(in); got != want {
			t.Errorf("intCastRounded(%g) = %d, want %d", in, got, want)
		}
		if got := intCastRoundedD(float64(in)); got != want {
			t.Errorf("intCastRoundedD(%g) = %d, want %d", in, got, want)
		}
	}
	dst := make([]int8, 4)
	floatToInt8(dst, []float32{2, -2, 0.5, -0.003})
	if dst[0] != 127 || dst[1] != -127 || dst[2] != 64 || dst[3] != 0 {
		t.Errorf("floatToInt8: %v", dst)
	}
}
