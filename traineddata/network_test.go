// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"errors"
	"fmt"
	"math"
	"testing"
)

func TestReadType(t *testing.T) {
	p := func(b []byte) *netParser { return &netParser{r: newReader(b, false)} }
	// By code.
	for code, want := range map[int8]NetType{1: NTInput, 9: NTSeries, int8(ntCount) - 1: NTDropout} {
		got, err := p([]byte{byte(code)}).readType()
		if err != nil || got != want {
			t.Errorf("code %d: %v %v", code, got, err)
		}
	}
	for _, code := range []int8{-1, -128, int8(ntCount), 127} {
		_, err := p([]byte{byte(code)}).readType()
		wantErr(t, fmt.Sprintf("code %d", code), err, ErrBadNetwork)
	}
	// By name.
	for name, want := range map[string]NetType{"Invalid": NTNone, "Input": NTInput, "Dropout": NTDropout, "LSTMBinarySoftmax": NTLSTMSoftmaxEncoded} {
		got, err := p((&bb{}).i8(0).str(name).b).readType()
		if err != nil || got != want {
			t.Errorf("name %q: %v %v", name, got, err)
		}
	}
	_, err := p((&bb{}).i8(0).str("Bogus").b).readType()
	wantErr(t, "unknown name", err, ErrBadNetwork)
	settled := func(b []byte) error {
		q := p(b)
		v, err := q.readType()
		_, err = settle(q.r, v, err)
		return err
	}
	wantErr(t, "no code", settled(nil), ErrTruncated)
	wantErr(t, "no name", settled([]byte{0}), ErrTruncated)
	wantErr(t, "name past end", settled((&bb{}).i8(0).u32(2).b), ErrTooLarge)
}

func TestNetTypeStrings(t *testing.T) {
	if NTSeries.String() != "Series" || NTDropout.String() != "Dropout" || NTNone.String() != "Invalid" {
		t.Error("type names")
	}
	if got := NetType(-1).String(); got != "NetType(-1)" {
		t.Errorf("got %q", got)
	}
	if got := ntCount.String(); got != fmt.Sprintf("NetType(%d)", int(ntCount)) {
		t.Errorf("got %q", got)
	}
	plumbing := map[NetType]bool{NTSeries: true, NTParallel: true, NTReplicated: true, NTParRLLSTM: true,
		NTParUDLSTM: true, NTPar2DLSTM: true, NTXReversed: true, NTYReversed: true, NTXYTranspose: true}
	for ty := NTNone; ty < ntCount; ty++ {
		if ty.IsPlumbing() != plumbing[ty] {
			t.Errorf("%v IsPlumbing", ty)
		}
	}
	if !NTSoftmax.IsFullyConnected() || NTLSTM.IsFullyConnected() || !NTSymClip.IsFullyConnected() {
		t.Error("IsFullyConnected")
	}
	if !NTLSTMSummary.IsLSTM() || NTSoftmax.IsLSTM() {
		t.Error("IsLSTM")
	}
}

func TestNodeLimits(t *testing.T) {
	leaf := inputNode(0, 1).b
	// Depth: 16 levels deep is fine, 17 is not.
	p := &netParser{r: newReader(leaf, false)}
	if _, err := p.parseNode(MaxNetworkDepth); err != nil {
		t.Errorf("depth %d: %v", MaxNetworkDepth, err)
	}
	p = &netParser{r: newReader(leaf, false)}
	_, err := p.parseNode(MaxNetworkDepth + 1)
	wantErr(t, "too deep", err, ErrTooDeep)
	// Node budget.
	p = &netParser{r: newReader(leaf, false), nodes: MaxNetworkNodes - 1}
	if _, err := p.parseNode(0); err != nil {
		t.Errorf("last node: %v", err)
	}
	p = &netParser{r: newReader(leaf, false), nodes: MaxNetworkNodes}
	_, err = p.parseNode(0)
	wantErr(t, "too many nodes", err, ErrTooLarge)
}

func TestNodeHeader(t *testing.T) {
	// Every truncation of a leaf is refused with a named error.
	leaf := inputNode(0, 1).b
	for n := 0; n < len(leaf); n++ {
		_, err := parseN(leaf[:n])
		if err == nil {
			t.Errorf("leaf truncated at %d accepted", n)
			continue
		}
		if !errorsIsAny(err, ErrTruncated, ErrTooLarge) {
			t.Errorf("leaf truncated at %d: %v", n, err)
		}
	}
	n, err := parseN(leaf)
	if err != nil || n.Shape != (StaticShape{1, 2, 3, 1, 5}) || n.Ni != 0 || n.No != 1 || n.Name != "in" {
		t.Errorf("input: %+v %v", n, err)
	}
	// Negative parameters, one at a time.
	for name, c := range map[string][3]int32{"ni": {-1, 0, 0}, "no": {0, -1, 0}, "nw": {0, 0, -1}} {
		b := (&bb{}).hdr(NTInput, 0, 0, c[0], c[1], c[2], "x").i32(0).i32(0).i32(0).i32(0).i32(0).b
		_, err := parseN(b)
		wantErr(t, "negative "+name, err, ErrBadNetwork)
	}
	// Zero is fine; the training state byte 1 is refused, 0 and 2 are not.
	for tr, want := range map[int8]error{0: nil, 1: ErrUnsupported, 2: nil, -1: nil} {
		b := (&bb{}).hdr(NTInput, tr, 0, 0, 0, 0, "x").i32(0).i32(0).i32(0).i32(0).i32(0).b
		_, err := parseN(b)
		if want == nil {
			wantOK(t, fmt.Sprintf("training %d", tr), err)
		} else {
			wantErr(t, fmt.Sprintf("training %d", tr), err, want)
		}
	}
	// A type with nothing to read is unsupported.
	_, err = parseN((&bb{}).hdr(NTDropout, 0, 0, 1, 1, 0, "d").b)
	wantErr(t, "dropout", err, ErrUnsupported)
	_, err = parseN((&bb{}).hdr(NTTensorFlow, 0, 0, 1, 1, 0, "d").b)
	wantErr(t, "tensorflow", err, ErrUnsupported)
	// A long layer name is accepted whole.
	long := make([]byte, 100)
	for i := range long {
		long[i] = 'n'
	}
	b := (&bb{}).hdr(NTInput, 0, 0, 0, 0, 0, string(long)).i32(0).i32(0).i32(0).i32(0).i32(0).b
	if n, err := parseN(b); err != nil || n.Name != string(long) {
		t.Errorf("long name: %v", err)
	}
	// The training error names the layer, truncated.
	b = (&bb{}).hdr(NTInput, 1, 0, 0, 0, 0, string(long)).b
	_, err = parseN(b)
	wantErr(t, "training long name", err, ErrUnsupported)
	if err != nil && len(err.Error()) > 200 {
		t.Errorf("error message not truncated: %d bytes", len(err.Error()))
	}
}

func errorsIsAny(err error, targets ...error) bool {
	for _, t := range targets {
		if errors.Is(err, t) {
			return true
		}
	}
	return false
}

func TestConvolve(t *testing.T) {
	mk := func(hx, hy, ni int32) []byte {
		return (&bb{}).hdr(NTConvolve, 0, 0, ni, 0, 0, "c").i32(hx).i32(hy).b
	}
	n, err := parseN(mk(1, 2, 3))
	if err != nil || n.HalfX != 1 || n.HalfY != 2 || n.No != 3*3*5 {
		t.Errorf("convolve: %+v %v", n, err)
	}
	if _, err := parseN(mk(0, 0, 1)); err != nil {
		t.Errorf("convolve 0,0,1: %v", err)
	}
	for name, c := range map[string][3]int32{"hx": {-1, 0, 1}, "hy": {0, -1, 1}, "ni 0": {0, 0, 0}} {
		_, err := parseN(mk(c[0], c[1], c[2]))
		wantErr(t, name, err, ErrBadNetwork)
	}
	// ni*(2hx+1)*(2hy+1) may reach MaxInt32 but not pass it.
	n, err = parseN(mk(0, 0, math.MaxInt32))
	if err != nil || n.No != math.MaxInt32 {
		t.Errorf("max convolve: %v", err)
	}
	_, err = parseN(mk(1, 0, math.MaxInt32))
	wantErr(t, "overflow ni", err, ErrOverflow)
	_, err = parseN(mk(math.MaxInt32, math.MaxInt32, math.MaxInt32))
	wantErr(t, "overflow all", err, ErrOverflow)
	_, err = parseN(mk(0, 0, 1)[:len(mk(0, 0, 1))-1])
	wantErr(t, "truncated", err, ErrTruncated)
	_, err = parseN(mk(0, 0, 1)[:len(mk(0, 0, 1))-5])
	wantErr(t, "truncated hx", err, ErrTruncated)
}

func TestMaxpoolReconfig(t *testing.T) {
	mk := func(ty NetType, xs, ys, ni int32) []byte {
		return (&bb{}).hdr(ty, 0, 0, ni, 0, 0, "m").i32(xs).i32(ys).b
	}
	n, err := parseN(mk(NTMaxpool, 2, 3, 4))
	if err != nil || n.XScale != 2 || n.YScale != 3 || n.No != 4 {
		t.Errorf("maxpool: %+v %v", n, err)
	}
	n, err = parseN(mk(NTReconfig, 2, 3, 4))
	if err != nil || n.XScale != 2 || n.YScale != 3 || n.No != 24 {
		t.Errorf("reconfig: %+v %v", n, err)
	}
	for _, ty := range []NetType{NTMaxpool, NTReconfig} {
		for name, c := range map[string][3]int32{"xs 0": {0, 1, 1}, "ys 0": {1, 0, 1}, "ni 0": {1, 1, 0}, "xs<0": {-1, 1, 1}, "ys<0": {1, -1, 1}} {
			_, err := parseN(mk(ty, c[0], c[1], c[2]))
			wantErr(t, fmt.Sprintf("%v %s", ty, name), err, ErrBadNetwork)
		}
		_, err := parseN(mk(ty, 1, 1, 1)[:len(mk(ty, 1, 1, 1))-1])
		wantErr(t, fmt.Sprintf("%v truncated", ty), err, ErrTruncated)
		_, err = parseN(mk(ty, 1, 1, 1)[:len(mk(ty, 1, 1, 1))-5])
		wantErr(t, fmt.Sprintf("%v truncated xs", ty), err, ErrTruncated)
	}
	// Reconfig outputs ni*xs*ys, which may reach MaxInt32 but not pass it.
	n, err = parseN(mk(NTReconfig, 1, 1, math.MaxInt32))
	if err != nil || n.No != math.MaxInt32 {
		t.Errorf("max reconfig: %v", err)
	}
	_, err = parseN(mk(NTReconfig, 2, 1, 1<<30))
	wantErr(t, "reconfig overflow", err, ErrOverflow)
	n, err = parseN(mk(NTReconfig, 1, 2, 1<<30-1))
	if err != nil || n.No != 1<<31-2 {
		t.Errorf("reconfig below the limit: %v", err)
	}
	// Maxpool ignores the scales for its width, but they are bounded all the same.
	n, err = parseN(mk(NTMaxpool, MaxScale, MaxScale, math.MaxInt32))
	if err != nil || n.No != math.MaxInt32 {
		t.Errorf("maxpool big scales: %v", err)
	}
	_, err = parseN(mk(NTMaxpool, math.MaxInt32, math.MaxInt32, math.MaxInt32))
	wantErr(t, "maxpool scales past the bound", err, ErrOverflow)
}

func TestFullyConnected(t *testing.T) {
	n, err := parseN(fcNode(NTTanh, 3, 2).b)
	if err != nil || n.W.Rows != 2 || n.W.Cols != 4 {
		t.Errorf("fc: %+v %v", n, err)
	}
	// Wrong rows, wrong columns.
	b := (&bb{}).hdr(NTSoftmax, 0, 0, 3, 2, 0, "f").floatW(3, 4).b
	_, err = parseN(b)
	wantErr(t, "rows", err, ErrBadNetwork)
	b = (&bb{}).hdr(NTSoftmax, 0, 0, 3, 2, 0, "f").floatW(2, 3).b
	_, err = parseN(b)
	wantErr(t, "cols", err, ErrBadNetwork)
	b = (&bb{}).hdr(NTSoftmax, 0, 0, 3, 2, 0, "f").floatW(2, 5).b
	_, err = parseN(b)
	wantErr(t, "cols too many", err, ErrBadNetwork)
	// Old float format.
	b = (&bb{}).hdr(NTSoftmax, 0, 0, 3, 2, 0, "f").u8(0).b
	_, err = parseN(b)
	wantErr(t, "old format", err, ErrUnsupported)
	// Int weights parse through the same path.
	b = (&bb{}).hdr(NTRelu, 0, 0, 1, 2, 0, "f").intW(2, 2, 127, 254).b
	n, err = parseN(b)
	if err != nil || !n.W.Int || n.W.Scales[0] != 1 || n.W.Scales[1] != 2 {
		t.Errorf("int fc: %+v %v", n, err)
	}
}

func TestWeights(t *testing.T) {
	parse := func(b []byte) (*Weights, error) {
		p := &netParser{r: newReader(b, false)}
		w, err := p.parseWeights()
		return settle(p.r, w, err)
	}
	w, err := parse((&bb{}).floatW(2, 3).b)
	if err != nil || w.Int || w.Rows != 2 || w.Cols != 3 || len(w.F) != 6 || w.F[5] != 0.5 {
		t.Errorf("float: %+v %v", w, err)
	}
	// Every truncation of a float and an int matrix is refused.
	for name, full := range map[string][]byte{
		"float": (&bb{}).floatW(2, 2).b,
		"int":   (&bb{}).intW(2, 2, 1, 2).b,
	} {
		for n := 0; n < len(full); n++ {
			_, err := parse(full[:n])
			if err == nil {
				t.Errorf("%s truncated at %d accepted", name, n)
			} else if !errorsIsAny(err, ErrTruncated, ErrTooLarge) {
				t.Errorf("%s truncated at %d: %v", name, n, err)
			}
		}
	}
	// The mode bit that marks the double format is required; the int8 bit
	// selects the int path and nothing else does.
	_, err = parse((&bb{}).u8(1).b)
	wantErr(t, "int without double bit", err, ErrUnsupported)
	_, err = parse((&bb{}).u8(4).b)
	wantErr(t, "adam without double bit", err, ErrUnsupported)
	w, err = parse((&bb{}).floatW(1, 1).b)
	if err != nil || w.Int {
		t.Errorf("mode 128: %+v %v", w, err)
	}
	m := (&bb{}).floatW(1, 1).b
	m[0] = 128 | 4
	if w, err = parse(m); err != nil || w.Int {
		t.Errorf("mode 128|4 read as int: %+v %v", w, err)
	}

	// Dimension caps: 65535 is fine, 65536 is not, in each position.
	_, err = parse((&bb{}).u8(128).u32(MaxMatrixDim + 1).u32(1).b)
	wantErr(t, "rows over cap", err, ErrTooLarge)
	_, err = parse((&bb{}).u8(128).u32(1).u32(MaxMatrixDim + 1).b)
	wantErr(t, "cols over cap", err, ErrTooLarge)
	w, err = parse((&bb{}).floatW(MaxMatrixDim, 1).b)
	if err != nil || w.Rows != MaxMatrixDim {
		t.Errorf("rows at cap: %v", err)
	}
	w, err = parse((&bb{}).floatW(1, MaxMatrixDim).b)
	if err != nil || w.Cols != MaxMatrixDim {
		t.Errorf("cols at cap: %v", err)
	}
	// Payload vs remaining bytes: an exact fit parses, one byte short does not.
	exact := (&bb{}).floatW(1, 1).b
	if _, err := parse(exact); err != nil {
		t.Errorf("exact float: %v", err)
	}
	_, err = parse(exact[:len(exact)-1])
	wantErr(t, "float short by one", err, ErrTruncated)
	_, err = parse((&bb{}).u8(128).u32(60000).u32(60000).b)
	wantErr(t, "large product, no data", err, ErrTruncated)
	_, err = parse((&bb{}).u8(129).u32(3).u32(3).b)
	wantErr(t, "int without data", err, ErrTruncated)
	exactInt := (&bb{}).intW(1, 1, 1).b
	if _, err := parse(exactInt); err != nil {
		t.Errorf("exact int: %v", err)
	}
	_, err = parse((&bb{}).u8(129).u32(1).u32(1).u8(0).b)
	wantErr(t, "int needs rows*cols+1 bytes", err, ErrTruncated)
	_, err = parse((&bb{}).u8(129).u32(2).u32(2).u8(0).raw(make([]byte, 3)).b)
	wantErr(t, "int one short", err, ErrTruncated)

	// Int matrices need at least one row and one column.
	for name, d := range map[string][2]uint32{"rows 0": {0, 1}, "cols 0": {1, 0}, "both 0": {0, 0}} {
		_, err := parse((&bb{}).u8(129).u32(d[0]).u32(d[1]).u8(0).u32(0).b)
		wantErr(t, "int "+name, err, ErrBadNetwork)
	}
	// So do float ones (review finding 4: a layer with no outputs hides behind
	// a header that claims some).
	for name, d := range map[string][2]uint32{"rows 0": {0, 1}, "cols 0": {1, 0}, "both 0": {0, 0}} {
		_, err := parse((&bb{}).floatW(d[0], d[1]).b)
		wantErr(t, "float "+name, err, ErrBadNetwork)
	}

	// Scales: at least one per row, and no more than the bytes that follow.
	_, err = parse((&bb{}).intW(2, 1, 1).b)
	wantErr(t, "fewer scales than rows", err, ErrTooLarge)
	w, err = parse((&bb{}).intW(2, 1, 1, 2).b)
	if err != nil || len(w.Scales) != 2 {
		t.Errorf("scales == rows: %v", err)
	}
	w, err = parse((&bb{}).intW(1, 1, 1, 2, 3).b)
	if err != nil || len(w.Scales) != 3 {
		t.Errorf("scales > rows: %v", err)
	}
	b := (&bb{}).u8(129).u32(1).u32(1).u8(0).u8(7).u32(2).f64(1).b
	_, err = parse(b)
	wantErr(t, "scales past the data", err, ErrTooLarge)
	b = (&bb{}).u8(129).u32(1).u32(1).u8(0).u8(7).u32(0xffffffff).b
	_, err = parse(b)
	wantErr(t, "huge scale count", err, ErrTooLarge)
	// Int8 payload is signed and row-major, scales are divided by 127.
	w, err = parse((&bb{}).u8(129).u32(1).u32(2).u8(0).u8(0xff).u8(5).u32(1).f64(127).b)
	if err != nil || w.I8[0] != -1 || w.I8[1] != 5 || w.Scales[0] != 1 || len(w.F) != 0 {
		t.Errorf("int payload: %+v %v", w, err)
	}

	// Finite values only: NaN and Inf are refused, MaxFloat32 is not.
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.MaxFloat32 * 2, -math.MaxFloat32 * 2} {
		b := (&bb{}).u8(128).u32(1).u32(1).raw(make([]byte, 8)).f64(v).b
		_, err := parse(b)
		wantErr(t, fmt.Sprintf("float weight %g", v), err, ErrBadNetwork)
		b = (&bb{}).u8(129).u32(1).u32(1).u8(0).u8(7).u32(1).f64(v).b
		_, err = parse(b)
		wantErr(t, fmt.Sprintf("int scale %g", v), err, ErrBadNetwork)
	}
	for _, v := range []float64{math.MaxFloat32, -math.MaxFloat32, 0, -2.5} {
		b := (&bb{}).u8(128).u32(1).u32(1).raw(make([]byte, 8)).f64(v).b
		w, err := parse(b)
		if err != nil || w.F[0] != float32(v) {
			t.Errorf("float weight %g: %v", v, err)
		}
		b = (&bb{}).u8(129).u32(1).u32(1).u8(0).u8(7).u32(1).f64(v).b
		w, err = parse(b)
		if err != nil || w.Scales[0] != float32(v/127) {
			t.Errorf("int scale %g: %v", v, err)
		}
	}
	// A bad value in the second position is found too.
	b = (&bb{}).u8(128).u32(1).u32(2).raw(make([]byte, 8)).f64(1).f64(math.NaN()).b
	_, err = parse(b)
	wantErr(t, "second weight NaN", err, ErrBadNetwork)
	b = (&bb{}).u8(129).u32(2).u32(1).u8(0).u8(7).u8(7).u32(2).f64(1).f64(math.NaN()).b
	_, err = parse(b)
	wantErr(t, "second scale NaN", err, ErrBadNetwork)
}

func TestPlumbing(t *testing.T) {
	in := func() *bb { return inputNode(2, 2) }
	// Valid series: header ni/no replaced by the children's.
	n, err := parseN(seriesOf(inputNode(0, 4), fcNode(NTTanh, 4, 3), fcNode(NTSoftmax, 3, 5)).b)
	if err != nil || n.Ni != 0 || n.No != 5 || len(n.Children) != 3 || n.Count() != 4 {
		t.Errorf("series: %+v %v", n, err)
	}
	// Child counts.
	hdr := func(ty NetType, size uint32) []byte { return (&bb{}).hdr(ty, 0, 0, 1, 1, 0, "p").u32(size).b }
	for _, c := range []struct {
		ty   NetType
		size uint32
	}{{NTSeries, 0}, {NTSeries, 1}, {NTParallel, 0}, {NTParallel, MaxPlumbingSize + 1}, {NTSeries, 0xffffffff},
		{NTXReversed, 0}, {NTXReversed, 2}, {NTYReversed, 2}, {NTXYTranspose, 2}, {NTXYTranspose, 0}} {
		_, err := parseN(hdr(c.ty, c.size))
		wantErr(t, fmt.Sprintf("%v with %d children", c.ty, c.size), err, ErrBadNetwork)
	}
	_, err = parseN(hdr(NTParallel, 1)[:len(hdr(NTParallel, 1))-1])
	wantErr(t, "truncated size", err, ErrTruncated)
	// A Parallel of one child is allowed, a Series of one is not.
	if _, err := parseN(plumbingOf(NTParallel, 0, 2, 0, in()).b); err != nil {
		t.Errorf("parallel of 1: %v", err)
	}
	for _, ty := range []NetType{NTXReversed, NTYReversed, NTXYTranspose} {
		n, err := parseN(plumbingOf(ty, 0, 0, 0, inputNode(7, 9)).b)
		if err != nil || n.Ni != 7 || n.No != 9 {
			t.Errorf("%v: %+v %v", ty, n, err)
		}
	}
	// A Parallel at exactly MaxPlumbingSize children parses.
	kids := make([]*bb, MaxPlumbingSize)
	for i := range kids {
		kids[i] = inputNode(1, 1)
	}
	n, err = parseN(plumbingOf(NTParallel, 0, 1, 0, kids...).b)
	if err != nil || n.No != MaxPlumbingSize || len(n.Children) != MaxPlumbingSize {
		t.Errorf("parallel of %d: %v", MaxPlumbingSize, err)
	}

	// Series chaining: child i's ni must equal child i-1's no.
	_, err = parseN(seriesOf(inputNode(0, 4), inputNode(5, 1)).b)
	wantErr(t, "series ni mismatch", err, ErrBadNetwork)
	_, err = parseN(seriesOf(inputNode(0, 4), inputNode(3, 1)).b)
	wantErr(t, "series ni mismatch low", err, ErrBadNetwork)
	n, err = parseN(seriesOf(inputNode(0, 4), inputNode(4, 7), inputNode(7, 1)).b)
	if err != nil || n.No != 1 {
		t.Errorf("series chain: %v", err)
	}
	// Series do not constrain the first child against the header.
	if _, err := parseN(plumbingOf(NTSeries, 0, 99, 99, inputNode(0, 4), inputNode(4, 1)).b); err != nil {
		t.Errorf("series header ni: %v", err)
	}
	// Parallel children must all take the header's ni, and their outputs add.
	_, err = parseN(plumbingOf(NTParallel, 0, 3, 0, inputNode(3, 1), inputNode(4, 1)).b)
	wantErr(t, "parallel ni mismatch", err, ErrBadNetwork)
	_, err = parseN(plumbingOf(NTParallel, 0, 3, 0, inputNode(3, 1), inputNode(2, 1)).b)
	wantErr(t, "parallel ni mismatch low", err, ErrBadNetwork)
	n, err = parseN(plumbingOf(NTParallel, 0, 3, 0, inputNode(3, 2), inputNode(3, 5)).b)
	if err != nil || n.No != 7 || n.Ni != 3 {
		t.Errorf("parallel sum: %+v %v", n, err)
	}
	// The parallel output sum may reach MaxInt32 but not pass it.
	n, err = parseN(plumbingOf(NTParallel, 0, 1, 0, inputNode(1, math.MaxInt32-1), inputNode(1, 1)).b)
	if err != nil || n.No != math.MaxInt32 {
		t.Errorf("parallel sum at the limit: %v", err)
	}
	_, err = parseN(plumbingOf(NTParallel, 0, 1, 0, inputNode(1, math.MaxInt32-1), inputNode(1, 2)).b)
	wantErr(t, "parallel overflow", err, ErrOverflow)
	_, err = parseN(plumbingOf(NTParallel, 0, 1, 0, inputNode(1, math.MaxInt32), inputNode(1, math.MaxInt32)).b)
	wantErr(t, "parallel overflow big", err, ErrOverflow)

	// A child failing aborts the parent.
	_, err = parseN(plumbingOf(NTParallel, 0, 1, 0, inputNode(1, 1), (&bb{}).hdr(NTDropout, 0, 0, 1, 1, 0, "d")).b)
	wantErr(t, "bad child", err, ErrUnsupported)

	// Layer-specific learning rates: a count and that many float32s follow.
	lr := func(cnt uint32, extra int) []byte {
		w := &bb{}
		w.raw(plumbingOf(NTParallel, NFLayerSpecificLR, 2, 0, in()).b).u32(cnt).raw(make([]byte, extra))
		return w.b
	}
	n, err = parseN(lr(2, 8))
	if err != nil || n.Flags != NFLayerSpecificLR {
		t.Errorf("lr: %v", err)
	}
	p := &netParser{r: newReader(lr(2, 8), false)}
	if _, err := p.parseNode(0); err != nil || p.r.remaining() != 0 {
		t.Errorf("lr not consumed: %v, %d left", err, p.r.remaining())
	}
	_, err = parseN(lr(2, 7))
	wantErr(t, "lr short", err, ErrTooLarge)
	_, err = parseN(lr(0xffffffff, 0))
	wantErr(t, "lr huge", err, ErrTooLarge)
	_, err = parseN(plumbingOf(NTParallel, NFLayerSpecificLR, 2, 0, in()).b)
	wantErr(t, "lr missing", err, ErrTruncated)
	// Without the flag the trailing bytes are left alone.
	p = &netParser{r: newReader(append(plumbingOf(NTParallel, 0, 2, 0, in()).b, 1, 2, 3, 4), false)}
	if _, err := p.parseNode(0); err != nil || p.r.remaining() != 4 {
		t.Errorf("trailing bytes consumed: %v, %d left", err, p.r.remaining())
	}
	// Other flag bits do not trigger the learning-rate block.
	p = &netParser{r: newReader(append(plumbingOf(NTParallel, NFAdam, 2, 0, in()).b, 1, 2, 3, 4), false)}
	if _, err := p.parseNode(0); err != nil || p.r.remaining() != 4 {
		t.Errorf("adam flag consumed bytes: %v, %d left", err, p.r.remaining())
	}
}

// goodLSTM serialises a 1-D LSTM with ni inputs and ns states.
func goodLSTM(ni, ns int32) *bb {
	return lstmNode(NTLSTM, ni, ns, ni+ns, uint32(ns), uint32(ni+ns+1), 4, nil)
}

func TestLSTM(t *testing.T) {
	n, err := parseN(goodLSTM(2, 3).b)
	if err != nil || n.NS != 3 || n.NA != 5 || n.NF != 0 || n.Is2D || n.Gates[3] == nil || n.Gates[4] != nil {
		t.Errorf("1-D lstm: %+v %v", n, err)
	}
	// Truncated at every point.
	full := goodLSTM(1, 1).b
	for k := 0; k < len(full); k++ {
		_, err := parseN(full[:k])
		if err == nil {
			t.Errorf("lstm truncated at %d accepted", k)
		} else if !errorsIsAny(err, ErrTruncated, ErrTooLarge) {
			t.Errorf("lstm truncated at %d: %v", k, err)
		}
	}
	// na mismatch in both directions.
	for _, na := range []int32{4, 6} {
		_, err := parseN(lstmNode(NTLSTM, 2, 3, na, 3, 6, 4, nil).b)
		wantErr(t, fmt.Sprintf("na=%d", na), err, ErrBadNetwork)
	}
	// Gate dimensions: the first fixes ns, the others must agree, and every
	// gate must have na+1 columns.
	bad := &bb{}
	bad.hdr(NTLSTM, 0, 0, 2, 3, 0, "l").i32(5).floatW(3, 6).floatW(2, 6).floatW(3, 6).floatW(3, 6)
	_, err = parseN(bad.b)
	wantErr(t, "gate rows", err, ErrBadNetwork)
	for g := 0; g < 4; g++ {
		bad = &bb{}
		bad.hdr(NTLSTM, 0, 0, 2, 3, 0, "l").i32(5)
		for k := 0; k < 4; k++ {
			if k == g {
				bad.floatW(3, 7)
			} else {
				bad.floatW(3, 6)
			}
		}
		_, err = parseN(bad.b)
		wantErr(t, fmt.Sprintf("gate %d cols", g), err, ErrBadNetwork)
		bad = &bb{}
		bad.hdr(NTLSTM, 0, 0, 2, 3, 0, "l").i32(5)
		for k := 0; k < 4; k++ {
			if k == g {
				bad.floatW(3, 5)
			} else {
				bad.floatW(3, 6)
			}
		}
		_, err = parseN(bad.b)
		wantErr(t, fmt.Sprintf("gate %d narrow", g), err, ErrBadNetwork)
	}
	// ns must equal no for the plain and summary layers.
	for _, ty := range []NetType{NTLSTM, NTLSTMSummary} {
		for _, no := range []int32{2, 4} {
			_, err := parseN(lstmNode(ty, 2, no, 5, 3, 6, 4, nil).b)
			wantErr(t, fmt.Sprintf("%v no=%d", ty, no), err, ErrBadNetwork)
		}
		if _, err := parseN(lstmNode(ty, 2, 3, 5, 3, 6, 4, nil).b); err != nil {
			t.Errorf("%v: %v", ty, err)
		}
	}

	// 2-D: na = ni + 2*ns, five gates.
	n, err = parseN(lstmNode(NTLSTM, 2, 3, 8, 3, 9, 5, nil).b)
	if err != nil || !n.Is2D || n.Gates[4] == nil || n.NA != 8 {
		t.Errorf("2-D lstm: %+v %v", n, err)
	}
	// A 2-D header with only four gates is truncated, and with a 1-D na but
	// five gates the fifth is simply not read.
	_, err = parseN(lstmNode(NTLSTM, 2, 3, 8, 3, 9, 4, nil).b)
	wantErr(t, "2-D missing gate", err, ErrTruncated)
	p := &netParser{r: newReader(lstmNode(NTLSTM, 2, 3, 5, 3, 6, 5, nil).b, false)}
	if _, err := p.parseNode(0); err != nil || p.r.remaining() != 1+4+4+8+8*18 {
		t.Errorf("1-D read the fifth gate: %v, %d left", err, p.r.remaining())
	}
	// 2-D with a wrong fifth gate.
	b := lstmNode(NTLSTM, 2, 3, 8, 3, 9, 4, nil)
	b.floatW(3, 8)
	_, err = parseN(b.b)
	wantErr(t, "2-D fifth gate cols", err, ErrBadNetwork)
	b = lstmNode(NTLSTM, 2, 3, 8, 3, 9, 4, nil)
	b.floatW(4, 9)
	_, err = parseN(b.b)
	wantErr(t, "2-D fifth gate rows", err, ErrBadNetwork)
	// na close to the 2-D formula but not equal.
	_, err = parseN(lstmNode(NTLSTM, 2, 3, 9, 3, 10, 5, nil).b)
	wantErr(t, "na 9", err, ErrBadNetwork)
	_, err = parseN(lstmNode(NTLSTM, 2, 3, 7, 3, 8, 4, nil).b)
	wantErr(t, "na 7", err, ErrBadNetwork)
}

func TestLSTMSoftmax(t *testing.T) {
	// LSTMSoftmax: nf = no. ni=2 ns=4 no=5 => na = 2+5+4.
	mk := func(sm *bb, na int32, rows, cols uint32) []byte {
		return lstmNode(NTLSTMSoftmax, 2, 5, na, rows, cols, 4, sm).b
	}
	n, err := parseN(mk(fcNode(NTSoftmax, 4, 5), 11, 4, 12))
	if err != nil || n.NF != 5 || n.NS != 4 || n.Softmax == nil || n.Count() != 2 {
		t.Errorf("lstm softmax: %+v %v", n, err)
	}
	// Encoded: nf = ceil(log2 no): no=5 => 3.
	enc := func(no int32, sm *bb, ns int32) []byte {
		nf := int32(0)
		for 1<<nf < no {
			nf++
		}
		return lstmNode(NTLSTMSoftmaxEncoded, 2, no, 2+nf+ns, uint32(ns), uint32(2+nf+ns+1), 4, sm).b
	}
	for no, nf := range map[int32]int{1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 8: 3, 9: 4} {
		n, err := parseN(enc(no, fcNode(NTSoftmax, 4, no), 4))
		if err != nil || n.NF != nf {
			t.Errorf("encoded no=%d: nf=%v err=%v want nf %d", no, func() int {
				if n != nil {
					return n.NF
				}
				return -1
			}(), err, nf)
		}
	}
	// Softmax child checks: type, ni, no.
	_, err = parseN(mk(inputNode(4, 5), 11, 4, 12))
	wantErr(t, "softmax child type", err, ErrBadNetwork)
	_, err = parseN(mk(fcNode(NTSoftmax, 3, 5), 11, 4, 12))
	wantErr(t, "softmax child ni", err, ErrBadNetwork)
	_, err = parseN(mk(fcNode(NTSoftmax, 5, 5), 11, 4, 12))
	wantErr(t, "softmax child ni high", err, ErrBadNetwork)
	_, err = parseN(mk(fcNode(NTSoftmax, 4, 4), 11, 4, 12))
	wantErr(t, "softmax child no", err, ErrBadNetwork)
	_, err = parseN(mk(fcNode(NTSoftmax, 4, 6), 11, 4, 12))
	wantErr(t, "softmax child no high", err, ErrBadNetwork)
	_, err = parseN(mk(nil, 11, 4, 12))
	wantErr(t, "softmax child missing", err, ErrTruncated)
	_, err = parseN(mk(&bb{b: []byte{9}}, 11, 4, 12))
	wantErr(t, "softmax child cut", err, ErrTruncated)
	// ns is free for the softmax variants (no is the softmax's width).
	if _, err := parseN(lstmNode(NTLSTMSoftmax, 2, 5, 2+5+3, 3, 11, 4, fcNode(NTSoftmax, 3, 5)).b); err != nil {
		t.Errorf("ns != no: %v", err)
	}
}
