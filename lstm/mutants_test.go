// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"errors"
	"strings"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

// bareL is a layer that cannot plan.
type bareL struct{}

func (bareL) forward(in *tensor, _ *tRand) (*tensor, error) { return in, nil }

func TestPlanOfRefusesALayerWithoutPlan(t *testing.T) {
	_, err := planOf(bareL{}, extent{1, 1, 1}, &cost{})
	wantIs(t, "no plan", err, ErrUnsupported)
	if err == nil || !strings.Contains(err.Error(), "has no plan") {
		t.Errorf("error %v does not say the layer has no plan", err)
	}
}

func TestFullyConnectedPlanRefusesADepthMismatch(t *testing.T) {
	fc := &fcL{ni: 2, no: 1, m: matrix{w: &traineddata.Weights{Rows: 1, Cols: 3}}}
	_, err := fc.plan(extent{1, 1, 3}, &cost{})
	wantIs(t, "fc depth", err, ErrShape)
	if o, err := fc.plan(extent{1, 1, 2}, &cost{}); err != nil || o != (extent{1, 1, 1}) {
		t.Errorf("matching depth: %+v, %v", o, err)
	}
}

func TestWantDepth(t *testing.T) {
	if err := wantDepth("x", extent{1, 1, 2}, 2); err != nil {
		t.Errorf("equal depths refused: %v", err)
	}
	wantIs(t, "wantDepth", wantDepth("x", extent{1, 1, 2}, 3), ErrShape)
}

func TestCostOutBounds(t *testing.T) {
	var c cost
	// A depth over the tensor cap on an empty plane: the plane is empty, so
	// only the depth bound can refuse it.
	_, err := c.out(0, 5, MaxTensorElems+1, 0)
	wantIs(t, "depth over the cap", err, ErrTooLarge)
	// A shape over the tensor cap but under the total budget: only the shape
	// check can refuse it, not the budget.
	_, err = c.out(1, MaxTensorElems, 2, 0)
	wantIs(t, "shape over the cap", err, ErrTooLarge)
	if c.elems != 0 || c.work != 0 {
		t.Errorf("a refused shape was charged: %+v", c)
	}
	o, err := c.out(2, 3, 4, 5)
	if err != nil || o != (extent{2, 3, 4}) || c.work != 5 || c.elems != 24 {
		t.Errorf("out(2,3,4,5) = %+v, %v, cost %+v", o, err, c)
	}
}

func TestReversedPlanShapes(t *testing.T) {
	in := extent{2, 3, 1}
	for _, tc := range []struct {
		kind  traineddata.NetType
		want  extent
		elems int64
	}{
		// The child halves the height of what it is given: of 2x3 as it is,
		// of 3x2 when transposed (and the result is transposed back).
		// elems: the child's output, then the input and output copies.
		{traineddata.NTXReversed, extent{1, 3, 1}, 3 + 6 + 3},
		{traineddata.NTYReversed, extent{1, 3, 1}, 3 + 6 + 3},
		{traineddata.NTXYTranspose, extent{2, 1, 1}, 2 + 6 + 2},
	} {
		var c cost
		o, err := (&reversedL{kind: tc.kind, child: &maxpoolL{xs: 1, ys: 2, ni: 1}}).plan(in, &c)
		if err != nil || o != tc.want {
			t.Errorf("%v: got %+v, %v, want %+v", tc.kind, o, err, tc.want)
		}
		if c.elems != tc.elems {
			t.Errorf("%v: charged %d elements, want %d", tc.kind, c.elems, tc.elems)
		}
	}
}

func TestNewReturnsTheBuildError(t *testing.T) {
	bad := &traineddata.Node{Type: traineddata.NTMaxpool, Ni: 1, No: 1}
	_, err := New(modelOf(seriesOf(inNode(8), bad)))
	wantIs(t, "bad scale", err, ErrUnsupported)
	if err == nil || !strings.Contains(err.Error(), "scale") {
		t.Errorf("New hid the build error: %v", err)
	}
	if errors.Is(err, ErrTooLarge) {
		t.Errorf("unexpected %v", err)
	}
}
