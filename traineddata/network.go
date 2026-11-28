// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of the network deserialisation of Tesseract: Network::CreateFromFile
// (src/lstm/network.cpp:215), Plumbing::DeSerialize (plumbing.cpp:219),
// LSTM::DeSerialize (lstm.cpp:253), WeightMatrix::DeSerialize
// (weightmatrix.cpp:307), (C) Google Inc., Apache-2.0.

package traineddata

import (
	"fmt"
	"math"
)

// MaxConvolveHalf bounds the half sizes of a Convolve layer (real models use 1).
const MaxConvolveHalf = 255

// MaxScale bounds the x and y scales of a Maxpool or Reconfig layer (real
// models use 2 or 3); with both under 256 the product ni*xs*ys is under
// 2^31 * 2^16 and cannot wrap an int64.
const MaxScale = 255

// NetType is a layer type (NetworkType in network.h).
type NetType int

// The numeric values are those of network.h; models store the type NAME
// (kTypeNames) except for very old files.
const (
	NTNone NetType = iota
	NTInput
	NTConvolve
	NTMaxpool
	NTParallel
	NTReplicated
	NTParRLLSTM
	NTParUDLSTM
	NTPar2DLSTM
	NTSeries
	NTReconfig
	NTXReversed
	NTYReversed
	NTXYTranspose
	NTLSTM
	NTLSTMSummary
	NTLogistic
	NTPosClip
	NTSymClip
	NTTanh
	NTRelu
	NTLinear
	NTSoftmax
	NTSoftmaxNoCTC
	NTLSTMSoftmax
	NTLSTMSoftmaxEncoded
	NTTensorFlow
	NTDropout
	ntCount
)

var typeNames = [ntCount]string{
	"Invalid", "Input", "Convolve", "Maxpool", "Parallel", "Replicated",
	"ParBidiLSTM", "DepParUDLSTM", "Par2dLSTM", "Series", "Reconfig",
	"RTLReversed", "TTBReversed", "XYTranspose", "LSTM", "SummLSTM",
	"Logistic", "LinLogistic", "LinTanh", "Tanh", "Relu", "Linear",
	"Softmax", "SoftmaxNoCTC", "LSTMSoftmax", "LSTMBinarySoftmax",
	"TensorFlow", "Dropout",
}

// String returns the serialised name of the type.
func (t NetType) String() string {
	if t < 0 || t >= ntCount {
		return fmt.Sprintf("NetType(%d)", int(t))
	}
	return typeNames[t]
}

// IsPlumbing reports whether the type holds child layers.
func (t NetType) IsPlumbing() bool {
	switch t {
	case NTSeries, NTParallel, NTReplicated, NTParRLLSTM, NTParUDLSTM, NTPar2DLSTM,
		NTXReversed, NTYReversed, NTXYTranspose:
		return true
	}
	return false
}

// IsFullyConnected reports whether the type is a FullyConnected variant.
func (t NetType) IsFullyConnected() bool {
	switch t {
	case NTSoftmax, NTSoftmaxNoCTC, NTRelu, NTTanh, NTLinear, NTLogistic, NTPosClip, NTSymClip:
		return true
	}
	return false
}

// IsLSTM reports whether the type is an LSTM variant.
func (t NetType) IsLSTM() bool {
	switch t {
	case NTLSTM, NTLSTMSummary, NTLSTMSoftmax, NTLSTMSoftmaxEncoded:
		return true
	}
	return false
}

// NetworkFlags (network.h:85).
const (
	NFLayerSpecificLR = 64
	NFAdam            = 128
)

// StaticShape is the 4-d tensor shape stored in an Input layer.
type StaticShape struct {
	Batch, Height, Width, Depth int32
	LossType                    int32
}

// Weights is a deserialised WeightMatrix: Rows outputs by Cols-1 inputs plus a
// bias column. Exactly one of I8 (with Scales) and F is set.
type Weights struct {
	Rows, Cols int
	Int        bool
	I8         []int8    // Rows*Cols, row-major, bias in the last column.
	Scales     []float32 // per row: stored scale / 127.
	F          []float32 // Rows*Cols.
}

// Node is one deserialised layer.
type Node struct {
	Type  NetType
	Name  string
	Ni    int
	No    int
	Flags int32

	Children []*Node // plumbing layers

	Shape StaticShape // Input

	HalfX, HalfY   int // Convolve
	XScale, YScale int // Maxpool, Reconfig

	W *Weights // FullyConnected

	// LSTM
	NA, NS, NF int
	Is2D       bool
	Gates      [5]*Weights // CI, GI, GF1, GO, GFS
	Softmax    *Node       // LSTMSoftmax variants
}

// Count returns the number of nodes in the subtree.
func (n *Node) Count() int {
	c := 1
	for _, ch := range n.Children {
		c += ch.Count()
	}
	if n.Softmax != nil {
		c += n.Softmax.Count()
	}
	return c
}

type netParser struct {
	r     *reader
	nodes int
}

func (p *netParser) fail(format string, a ...any) error {
	return fmt.Errorf("%w: %s", ErrBadNetwork, fmt.Sprintf(format, a...))
}

func (p *netParser) readType() (NetType, error) {
	d, _ := p.r.i8() // a short read is 0 here, and is reported by the checkpoint in parseNetwork
	if d != 0 {
		if d < 0 || NetType(d) >= ntCount {
			return NTNone, p.fail("layer type code %d", d)
		}
		return NetType(d), nil
	}
	name, _ := p.r.str()
	for i := NetType(0); i < ntCount; i++ {
		if typeNames[i] == name {
			return i, nil
		}
	}
	return NTNone, p.fail("layer type name %q", truncate(name, 40))
}

// parseNode reads one layer, refusing what the recogniser cannot run.
func (p *netParser) parseNode(depth int) (*Node, error) {
	if depth > MaxNetworkDepth {
		return nil, fmt.Errorf("%w: more than %d levels", ErrTooDeep, MaxNetworkDepth)
	}
	p.nodes++
	if p.nodes > MaxNetworkNodes {
		return nil, fmt.Errorf("%w: more than %d layers", ErrTooLarge, MaxNetworkNodes)
	}
	typ, err := p.readType()
	if err != nil {
		return nil, err
	}
	// A short read is a zero here and sticks in the reader; parseNetwork looks
	// at it once, after the whole parse, and it overrides whatever the zeros made
	// the checks below say.
	training, _ := p.r.i8()
	_, _ = p.r.i8() // needs_to_backprop
	n := &Node{Type: typ}
	n.Flags, _ = p.r.i32()
	ni, _ := p.r.i32()
	no, _ := p.r.i32()
	nw, _ := p.r.i32()
	n.Name, _ = p.r.str()
	if ni < 0 || no < 0 || nw < 0 {
		return nil, p.fail("negative parameters type=%v ni=%d no=%d weights=%d", typ, ni, no, nw)
	}
	n.Ni, n.No = int(ni), int(no)
	if training == 1 { // TS_ENABLED: weight matrices carry training state.
		return nil, fmt.Errorf("%w: layer %q saved in training mode", ErrUnsupported, truncate(n.Name, 40))
	}
	switch {
	case typ == NTInput:
		s := &n.Shape
		for _, f := range []*int32{&s.Batch, &s.Height, &s.Width, &s.Depth, &s.LossType} {
			*f, _ = p.r.i32()
		}
		// An Input's outputs are its depth: a header that says otherwise (a
		// trailing Input hiding the true output size of the layers before it)
		// is what Net.No would then trust.
		if int64(s.Depth) != int64(n.No) {
			return nil, p.fail("input no=%d but depth %d", n.No, s.Depth)
		}
	case typ == NTConvolve:
		hx, _ := p.r.i32()
		hy, _ := p.r.i32()
		if hx < 0 || hy < 0 || n.Ni <= 0 {
			return nil, p.fail("convolve half sizes %d,%d ni=%d", hx, hy, n.Ni)
		}
		// The half sizes are bounded before they are multiplied: with them under
		// 256 the product is under 2^31 * 511 * 511 and cannot wrap an int64.
		if hx > MaxConvolveHalf || hy > MaxConvolveHalf {
			return nil, fmt.Errorf("%w: convolve half sizes %d,%d exceed %d", ErrOverflow, hx, hy, MaxConvolveHalf)
		}
		n.HalfX, n.HalfY = int(hx), int(hy)
		no64 := int64(n.Ni) * (2*int64(hx) + 1) * (2*int64(hy) + 1)
		if no64 > math.MaxInt32 {
			return nil, fmt.Errorf("%w: convolve %d*(2*%d+1)*(2*%d+1)", ErrOverflow, n.Ni, hx, hy)
		}
		n.No = int(no64) // the layer recomputes no from its geometry
	case typ == NTMaxpool || typ == NTReconfig:
		xs, _ := p.r.i32()
		ys, _ := p.r.i32()
		if xs <= 0 || ys <= 0 || n.Ni <= 0 {
			return nil, p.fail("scale %d,%d ni=%d", xs, ys, n.Ni)
		}
		// Bounded before they are multiplied, like the Convolve half sizes.
		if xs > MaxScale || ys > MaxScale {
			return nil, fmt.Errorf("%w: %v scale %d,%d exceeds %d", ErrOverflow, typ, xs, ys, MaxScale)
		}
		n.XScale, n.YScale = int(xs), int(ys)
		want := int64(n.Ni)
		if typ == NTReconfig {
			want = int64(n.Ni) * int64(xs) * int64(ys)
		}
		if want > math.MaxInt32 {
			return nil, fmt.Errorf("%w: %v ni=%d scale %dx%d", ErrOverflow, typ, n.Ni, xs, ys)
		}
		n.No = int(want)
	case typ.IsPlumbing():
		if err := p.parsePlumbing(n, depth); err != nil {
			return nil, err
		}
	case typ.IsFullyConnected():
		if n.W, err = p.parseWeights(); err != nil {
			return nil, err
		}
		if n.W.Rows != n.No || n.W.Cols != n.Ni+1 {
			return nil, p.fail("fully connected weights %dx%d vs ni=%d no=%d", n.W.Rows, n.W.Cols, n.Ni, n.No)
		}
	case typ.IsLSTM():
		if err := p.parseLSTM(n, depth); err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("%w: layer type %v", ErrUnsupported, typ)
	}
	return n, nil
}

func (p *netParser) parsePlumbing(n *Node, depth int) error {
	size, _ := p.r.u32()
	if size > MaxPlumbingSize || size == 0 || (n.Type == NTSeries && size == 1) {
		return p.fail("%v with %d children", n.Type, size)
	}
	if (n.Type == NTXReversed || n.Type == NTYReversed || n.Type == NTXYTranspose) && size != 1 {
		return p.fail("%v with %d children", n.Type, size)
	}
	no := 0
	for i := uint32(0); i < size; i++ {
		c, err := p.parseNode(depth + 1)
		if err != nil {
			return err
		}
		if len(n.Children) > 0 {
			if n.Type == NTSeries {
				if no != c.Ni {
					return p.fail("series child %d has ni=%d after no=%d", i, c.Ni, no)
				}
			} else if n.Ni != c.Ni {
				return p.fail("parallel child %d has ni=%d, want %d", i, c.Ni, n.Ni)
			}
		}
		if n.Type == NTSeries {
			no = c.No
		} else {
			if int64(no)+int64(c.No) > math.MaxInt32 {
				return fmt.Errorf("%w: parallel outputs", ErrOverflow)
			}
			no += c.No
		}
		n.Children = append(n.Children, c)
	}
	if n.Flags&NFLayerSpecificLR != 0 {
		cnt, _ := p.r.vecCount(4)
		_, _ = p.r.take(cnt * 4)
	}
	// The header value of ni/no is what the parent validated against; keep it
	// consistent with the children.
	switch n.Type {
	case NTSeries:
		n.Ni, n.No = n.Children[0].Ni, no
	case NTXReversed, NTYReversed, NTXYTranspose:
		n.Ni, n.No = n.Children[0].Ni, n.Children[0].No
	default:
		n.No = no
	}
	return nil
}

// encodedBits is the smallest nf with 1<<nf >= no, the width of the binary
// code of an encoded softmax. no comes from an int32 header, so 31 bits always
// suffice; it works in int64 and stops at 31, so it ends on a 32-bit int too,
// where 1<<31 is negative and the loop would never finish.
func encodedBits(no int) int {
	nf := 0
	for nf < 31 && int64(1)<<nf < int64(no) {
		nf++
	}
	return nf
}

func (p *netParser) parseLSTM(n *Node, depth int) error {
	na, _ := p.r.i32()
	switch n.Type {
	case NTLSTMSoftmax:
		n.NF = n.No
	case NTLSTMSoftmaxEncoded:
		n.NF = encodedBits(n.No)
	}
	n.NA = int(na)
	for w := 0; w < 5; w++ {
		if w == 4 && !n.Is2D {
			continue
		}
		g, err := p.parseWeights()
		if err != nil {
			return err
		}
		n.Gates[w] = g
		if w == 0 {
			n.NS = n.Gates[0].Rows
			n.Is2D = int64(n.NA)-int64(n.NF) == int64(n.Ni)+2*int64(n.NS)
		}
	}
	mult := int64(1)
	if n.Is2D {
		mult = 2
	}
	if int64(n.NA) != int64(n.Ni)+int64(n.NF)+mult*int64(n.NS) {
		return p.fail("lstm na=%d ni=%d nf=%d ns=%d", n.NA, n.Ni, n.NF, n.NS)
	}
	for w := 0; w < 5; w++ {
		if w == 4 && !n.Is2D {
			continue
		}
		if g := n.Gates[w]; g.Rows != n.NS || g.Cols != n.NA+1 {
			return p.fail("lstm gate %d is %dx%d, want %dx%d", w, g.Rows, g.Cols, n.NS, n.NA+1)
		}
	}
	if (n.Type == NTLSTM || n.Type == NTLSTMSummary) && n.NS != n.No {
		return p.fail("lstm ns=%d no=%d", n.NS, n.No)
	}
	if n.Type == NTLSTMSoftmax || n.Type == NTLSTMSoftmaxEncoded {
		sm, err := p.parseNode(depth + 1)
		if err != nil {
			return err
		}
		if !sm.Type.IsFullyConnected() || sm.Ni != n.NS || sm.No != n.No {
			return p.fail("lstm softmax layer type=%v ni=%d no=%d", sm.Type, sm.Ni, sm.No)
		}
		n.Softmax = sm
	}
	return nil
}

// parseWeights reads a WeightMatrix saved by a non-training recogniser.
func (p *netParser) parseWeights() (*Weights, error) {
	r := p.r
	mode, _ := r.u8() // 0 after a short read: refused below, and the sticky error wins
	const (
		kInt8   = 1
		kAdam   = 4
		kDouble = 128
	)
	if mode&kDouble == 0 {
		return nil, fmt.Errorf("%w: old float weight format", ErrUnsupported)
	}
	w := &Weights{Int: mode&kInt8 != 0}
	rows, cols, err := p.matrixDims(w.Int)
	if err != nil {
		return nil, err
	}
	w.Rows, w.Cols = rows, cols
	if rows < 1 || cols < 1 {
		return nil, p.fail("weight matrix %dx%d", rows, cols)
	}
	if w.Int {
		_, _ = r.u8() // empty_ element
		raw, _ := r.take(rows * cols)
		w.I8 = make([]int8, len(raw))
		for i, b := range raw {
			w.I8[i] = int8(b)
		}
		size, _ := r.u32()
		if size > 100_000_000 || int64(size)*8 > int64(r.remaining()) || int64(size) < int64(rows) {
			return nil, fmt.Errorf("%w: %d scales for %d rows", ErrTooLarge, size, rows)
		}
		w.Scales = make([]float32, size)
		for i := range w.Scales {
			v, _ := r.f64()
			if math.IsNaN(v) || math.Abs(v) > math.MaxFloat32 {
				return nil, p.fail("scale %g does not fit a float", v)
			}
			w.Scales[i] = float32(v / 127)
		}
		return w, nil
	}
	_, _ = r.take(8) // empty_ element (double)
	w.F = make([]float32, rows*cols)
	for i := range w.F {
		v, _ := r.f64()
		if math.IsNaN(v) || math.Abs(v) > math.MaxFloat32 {
			return nil, p.fail("weight %g does not fit a float", v)
		}
		w.F[i] = float32(v)
	}
	return w, nil
}

// matrixDims reads and validates the two uint32 dimensions of a
// GENERIC_2D_ARRAY and checks the payload fits in the remaining bytes.
func (p *netParser) matrixDims(intElem bool) (int, int, error) {
	s1, _ := p.r.u32()
	s2, _ := p.r.u32()
	if s1 > MaxMatrixDim || s2 > MaxMatrixDim {
		return 0, 0, fmt.Errorf("%w: matrix %dx%d", ErrTooLarge, s1, s2)
	}
	elem := int64(8)
	if intElem {
		elem = 1
	}
	if (int64(s1)*int64(s2)+1)*elem > int64(p.r.remaining()) {
		return 0, 0, fmt.Errorf("%w: matrix %dx%d with %d bytes remaining", ErrTruncated, s1, s2, p.r.remaining())
	}
	return int(s1), int(s2), nil
}
