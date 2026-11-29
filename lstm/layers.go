// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of the Forward passes of Convolve, Maxpool, Reconfig, Reversed,
// Parallel, Series, FullyConnected and LSTM (src/lstm/*.cpp),
// (C) Google Inc., Apache-2.0.

package lstm

import (
	"fmt"
	"sync"

	"github.com/go-simd/int8dot"

	"github.com/go-images/ocr/traineddata"
)

// layer is one executable network node. forward must not retain in.
type layer interface {
	forward(in *tensor, rng *tRand) (*tensor, error)
}

func build(n *traineddata.Node) (layer, error) {
	switch n.Type {
	case traineddata.NTInput:
		return identityL{}, nil
	case traineddata.NTSeries:
		s := seriesL{}
		for _, c := range n.Children {
			l, err := build(c)
			if err != nil {
				return nil, err
			}
			s = append(s, l)
		}
		return s, nil
	case traineddata.NTParallel, traineddata.NTParRLLSTM, traineddata.NTParUDLSTM:
		if len(n.Children) == 0 {
			return nil, fmt.Errorf("%w: %v with no children", ErrUnsupported, n.Type)
		}
		p := parallelL{}
		for _, c := range n.Children {
			l, err := build(c)
			if err != nil {
				return nil, err
			}
			p = append(p, l)
		}
		return p, nil
	case traineddata.NTXReversed, traineddata.NTYReversed, traineddata.NTXYTranspose:
		if len(n.Children) != 1 {
			return nil, fmt.Errorf("%w: %v with %d children", ErrUnsupported, n.Type, len(n.Children))
		}
		l, err := build(n.Children[0])
		if err != nil {
			return nil, err
		}
		return &reversedL{kind: n.Type, child: l}, nil
	case traineddata.NTConvolve:
		return &convolveL{hx: n.HalfX, hy: n.HalfY, ni: n.Ni}, nil
	case traineddata.NTMaxpool, traineddata.NTReconfig:
		if n.XScale < 1 || n.YScale < 1 {
			return nil, fmt.Errorf("%w: %v scale %dx%d", ErrUnsupported, n.Type, n.XScale, n.YScale)
		}
		if n.Type == traineddata.NTMaxpool {
			return &maxpoolL{xs: n.XScale, ys: n.YScale, ni: n.Ni}, nil
		}
		return &reconfigL{xs: n.XScale, ys: n.YScale, ni: n.Ni}, nil
	case traineddata.NTLSTM, traineddata.NTLSTMSummary:
		if n.Is2D {
			return nil, fmt.Errorf("%w: 2-D LSTM", ErrUnsupported)
		}
		return newLSTM(n), nil
	}
	if n.Type.IsFullyConnected() {
		return newFC(n), nil
	}
	return nil, fmt.Errorf("%w: %v", ErrUnsupported, n.Type)
}

type identityL struct{}

func (identityL) forward(in *tensor, _ *tRand) (*tensor, error) { return in, nil }

type seriesL []layer

func (s seriesL) forward(in *tensor, rng *tRand) (*tensor, error) {
	var err error
	for _, l := range s {
		if in, err = l.forward(in, rng); err != nil {
			return nil, err
		}
	}
	return in, nil
}

type parallelL []layer

func (p parallelL) forward(in *tensor, rng *tRand) (*tensor, error) {
	outs := make([]*tensor, len(p))
	d := 0
	for k, l := range p {
		o, err := l.forward(in, rng)
		if err != nil {
			return nil, err
		}
		if k > 0 && (o.h != outs[0].h || o.w != outs[0].w || o.isInt != outs[0].isInt) {
			return nil, fmt.Errorf("%w: parallel outputs %dx%d and %dx%d", ErrShape, outs[0].h, outs[0].w, o.h, o.w)
		}
		outs[k] = o
		d += o.d
	}
	out, err := newTensor(outs[0].h, outs[0].w, d, outs[0].isInt)
	if err != nil {
		return nil, err
	}
	for s := 0; s < out.steps(); s++ {
		off := 0
		for _, o := range outs {
			out.copyStep(s, off, o.d, o, s)
			off += o.d
		}
	}
	return out, nil
}

type reversedL struct {
	kind  traineddata.NetType
	child layer
}

func (r *reversedL) forward(in *tensor, rng *tRand) (*tensor, error) {
	var rin *tensor
	switch r.kind {
	case traineddata.NTXReversed:
		rin = in.reverseX()
	case traineddata.NTYReversed:
		rin = in.reverseY()
	default:
		rin = in.transposeXY()
	}
	rout, err := r.child.forward(rin, rng)
	if err != nil {
		return nil, err
	}
	switch r.kind {
	case traineddata.NTXReversed:
		return rout.reverseX(), nil
	case traineddata.NTYReversed:
		return rout.reverseY(), nil
	}
	return rout.transposeXY(), nil
}

// convolveL is Convolve: each output step is the (2hx+1) x (2hy+1)
// neighbourhood, features ordered x outer, y inner; out-of-image cells are
// random (Tesseract's choice, reproduced with TRand).
type convolveL struct{ hx, hy, ni int }

func (c *convolveL) forward(in *tensor, rng *tRand) (*tensor, error) {
	if in.d != c.ni {
		return nil, fmt.Errorf("%w: convolve input depth %d, want %d", ErrShape, in.d, c.ni)
	}
	yScale := 2*c.hy + 1
	out, err := newTensor(in.h, in.w, c.ni*yScale*(2*c.hx+1), in.isInt)
	if err != nil {
		return nil, err
	}
	for y := 0; y < in.h; y++ {
		for x := 0; x < in.w; x++ {
			t := y*in.w + x
			off := 0
			for dx := -c.hx; dx <= c.hx; dx++ {
				sx := x + dx
				if sx < 0 || sx >= in.w {
					out.randomize(t, off, yScale*c.ni, rng)
					off += yScale * c.ni
					continue
				}
				for dy := -c.hy; dy <= c.hy; dy++ {
					sy := y + dy
					if sy < 0 || sy >= in.h {
						out.randomize(t, off, c.ni, rng)
					} else {
						out.copyStep(t, off, c.ni, in, sy*in.w+sx)
					}
					off += c.ni
				}
			}
		}
	}
	return out, nil
}

type maxpoolL struct{ xs, ys, ni int }

func (m *maxpoolL) forward(in *tensor, _ *tRand) (*tensor, error) {
	if in.d != m.ni {
		return nil, fmt.Errorf("%w: maxpool input depth %d, want %d", ErrShape, in.d, m.ni)
	}
	oh, ow := in.h/m.ys, in.w/m.xs
	out := alloc(oh, ow, m.ni, in.isInt) // no larger than in: xs, ys >= 1
	for oy := 0; oy < oh; oy++ {
		for ox := 0; ox < ow; ox++ {
			o := oy*ow + ox
			out.copyStep(o, 0, m.ni, in, (oy*m.ys)*in.w+ox*m.xs)
			for dy := 0; dy < m.ys; dy++ {
				for dx := 0; dx < m.xs; dx++ {
					s := (oy*m.ys+dy)*in.w + ox*m.xs + dx
					if in.isInt {
						a, b := out.is(o), in.is(s)
						for k := range a {
							if b[k] > a[k] {
								a[k] = b[k]
							}
						}
					} else {
						a, b := out.fs(o), in.fs(s)
						for k := range a {
							if b[k] > a[k] {
								a[k] = b[k]
							}
						}
					}
				}
			}
		}
	}
	return out, nil
}

type reconfigL struct{ xs, ys, ni int }

func (r *reconfigL) forward(in *tensor, _ *tRand) (*tensor, error) {
	if in.d != r.ni {
		return nil, fmt.Errorf("%w: reconfig input depth %d, want %d", ErrShape, in.d, r.ni)
	}
	oh, ow := in.h/r.ys, in.w/r.xs
	out := alloc(oh, ow, r.ni*r.xs*r.ys, in.isInt) // the same elements as in, or fewer: xs, ys >= 1
	for oy := 0; oy < oh; oy++ {
		for ox := 0; ox < ow; ox++ {
			for dx := 0; dx < r.xs; dx++ {
				for dy := 0; dy < r.ys; dy++ {
					out.copyStep(oy*ow+ox, (dx*r.ys+dy)*r.ni, r.ni, in, (oy*r.ys+dy)*in.w+ox*r.xs+dx)
				}
			}
		}
	}
	return out, nil
}

// matrix is a weight matrix with its lazily built float copy.
type matrix struct {
	w    *traineddata.Weights
	once sync.Once
	wf   []float32 // int weights dequantised: i8 * (scale*127), bias column included
}

func (m *matrix) float() []float32 {
	if !m.w.Int {
		return m.w.F
	}
	m.once.Do(func() {
		m.wf = make([]float32, len(m.w.I8))
		for r := 0; r < m.w.Rows; r++ {
			s := m.w.Scales[r] * 127
			for c := 0; c < m.w.Cols; c++ {
				m.wf[r*m.w.Cols+c] = float32(m.w.I8[r*m.w.Cols+c]) * s
			}
		}
	})
	return m.wf
}

// dotInt computes out[i] = (w[i,:n].u + w[i,n]*127) * scale[i] with an exact
// int32 accumulation (WeightMatrix::MatrixDotVector, int path). The sum is
// go-simd/int8dot.Dot, whose result is the exact integer sum on every
// architecture (its differential tests hold it bit-identical to the scalar
// loop it replaces, and TestDotIntExact here does the same on this module's
// shapes), so the output is unchanged: the bound against the previous path is
// zero, not an epsilon.
func (m *matrix) dotInt(u []int8, out []float32) {
	w := m.w
	n := w.Cols - 1
	u = u[:n]
	for i := 0; i < w.Rows; i++ {
		row := w.I8[i*w.Cols : (i+1)*w.Cols]
		s := int8dot.Dot(row[:n], u)
		s += int32(row[n]) * 127
		out[i] = float32(s) * w.Scales[i]
	}
}

// dotFloat computes out[i] = w[i,:n].u + w[i,n].
func (m *matrix) dotFloat(u []float32, out []float32) {
	w := m.w
	wf := m.float()
	n := w.Cols - 1
	u = u[:n]
	for i := 0; i < w.Rows; i++ {
		row := wf[i*w.Cols : (i+1)*w.Cols]
		var s float32
		for j, x := range u {
			s += row[j] * x
		}
		out[i] = s + row[n]
	}
}

type fcL struct {
	m    matrix
	typ  traineddata.NetType
	ni   int
	no   int
	soft bool
}

func newFC(n *traineddata.Node) *fcL {
	l := &fcL{typ: n.Type, ni: n.Ni, no: n.No}
	l.m.w = n.W
	l.soft = n.Type == traineddata.NTSoftmax || n.Type == traineddata.NTSoftmaxNoCTC
	return l
}

func (l *fcL) activate(v []float32) {
	switch l.typ {
	case traineddata.NTTanh:
		for i, x := range v {
			v[i] = tanh(x)
		}
	case traineddata.NTLogistic:
		for i, x := range v {
			v[i] = logistic(x)
		}
	case traineddata.NTPosClip:
		for i, x := range v {
			v[i] = clipF(x)
		}
	case traineddata.NTSymClip:
		for i, x := range v {
			v[i] = clipG(x)
		}
	case traineddata.NTRelu:
		for i, x := range v {
			v[i] = relu(x)
		}
	case traineddata.NTSoftmax, traineddata.NTSoftmaxNoCTC:
		softmaxInPlace(v)
	}
}

func (l *fcL) forward(in *tensor, _ *tRand) (*tensor, error) {
	if in.d != l.ni {
		return nil, fmt.Errorf("%w: fully connected input depth %d, want %d", ErrShape, in.d, l.ni)
	}
	outInt := l.m.w.Int && !l.soft
	out, err := newTensor(in.h, in.w, l.no, outInt)
	if err != nil {
		return nil, err
	}
	tmp := make([]float32, l.no)
	useInt := in.isInt && l.m.w.Int
	if in.isInt && !useInt {
		in = in.toFloat()
	}
	for s := 0; s < in.steps(); s++ {
		if useInt {
			l.m.dotInt(in.is(s), tmp)
		} else {
			l.m.dotFloat(in.fs(s), tmp)
		}
		l.activate(tmp)
		if outInt {
			floatToInt8(out.is(s), tmp)
		} else {
			copy(out.fs(s), tmp)
		}
	}
	return out, nil
}

// Gate indices of an LSTM (lstm.h).
const (
	gCI = iota
	gGI
	gGF1
	gGO
	gateCount
)

type lstmL struct {
	gates   [gateCount]matrix
	ni, ns  int
	summary bool
	isInt   bool
}

func newLSTM(n *traineddata.Node) *lstmL {
	l := &lstmL{ni: n.Ni, ns: n.NS, summary: n.Type == traineddata.NTLSTMSummary}
	for g := 0; g < gateCount; g++ {
		l.gates[g].w = n.Gates[g]
	}
	l.isInt = n.Gates[0].Int
	return l
}

func (l *lstmL) forward(in *tensor, _ *tRand) (*tensor, error) {
	if in.d != l.ni {
		return nil, fmt.Errorf("%w: lstm input depth %d, want %d", ErrShape, in.d, l.ni)
	}
	for g := 1; g < gateCount; g++ {
		if l.gates[g].w.Int != l.isInt {
			return nil, fmt.Errorf("%w: lstm mixes int and float gates", ErrUnsupported)
		}
	}
	if l.isInt {
		in = in.toInt()
	} else {
		in = in.toFloat()
	}
	ow := in.w
	if l.summary {
		ow = 1
	}
	out, err := newTensor(in.h, ow, l.ns, l.isInt)
	if err != nil {
		return nil, err
	}
	ns, na := l.ns, l.ni+l.ns
	state := make([]float32, ns)
	curr := make([]float32, ns)
	var gate [gateCount][]float32
	for g := range gate {
		gate[g] = make([]float32, ns)
	}
	srcI := make([]int8, na)
	srcF := make([]float32, na)
	for y := 0; y < in.h; y++ {
		for x := 0; x < in.w; x++ {
			s := y*in.w + x
			if l.isInt {
				copy(srcI, in.is(s))
				floatToInt8(srcI[l.ni:], curr)
				for g := 0; g < gateCount; g++ {
					l.gates[g].dotInt(srcI, gate[g])
				}
			} else {
				copy(srcF, in.fs(s))
				copy(srcF[l.ni:], curr)
				for g := 0; g < gateCount; g++ {
					l.gates[g].dotFloat(srcF, gate[g])
				}
			}
			for k := 0; k < ns; k++ {
				ci := tanh(gate[gCI][k])
				gi := logistic(gate[gGI][k])
				gf := logistic(gate[gGF1][k])
				go_ := logistic(gate[gGO][k])
				st := state[k]*gf + ci*gi
				if st > stateClip {
					st = stateClip
				} else if st < -stateClip {
					st = -stateClip
				}
				state[k] = st
				curr[k] = tanh(st) * go_
			}
			last := x == in.w-1
			if !l.summary || last {
				o := s
				if l.summary {
					o = y
				}
				if l.isInt {
					floatToInt8(out.is(o), curr)
				} else {
					copy(out.fs(o), curr)
				}
			}
			if last {
				clear(state)
				clear(curr)
			}
		}
	}
	return out, nil
}
