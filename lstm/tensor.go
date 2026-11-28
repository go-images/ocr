// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of the tensor conventions of NetworkIO (src/lstm/networkio.h),
// (C) Google Inc., Apache-2.0.

// Package lstm runs a Tesseract LSTM recogniser (the network of a
// .traineddata file read by package traineddata) in pure Go, on one image of a
// text line, and decodes the output with a greedy CTC pass.
package lstm

import (
	"errors"
	"fmt"
)

// Errors returned by the package.
var (
	// ErrUnsupported means the network has a layer the runner does not execute.
	ErrUnsupported = errors.New("lstm: unsupported layer")
	// ErrShape means a tensor does not have the shape a layer expects.
	ErrShape = errors.New("lstm: tensor shape mismatch")
	// ErrTooLarge means an input or an intermediate tensor exceeds MaxTensorElems.
	ErrTooLarge = errors.New("lstm: tensor too large")
	// ErrImage means the input image is unusable.
	ErrImage = errors.New("lstm: bad input image")
)

// MaxTensorElems bounds any intermediate tensor (H*W*D). A 36-pixel line of
// 32768 pixels has about 10M elements after the first convolution.
const MaxTensorElems = 1 << 28

// tensor is a H x W x D array, batch 1, with t = y*W + x the time step. A
// tensor is int8 (isInt) with the value v/127, or float32.
type tensor struct {
	h, w, d int
	isInt   bool
	f       []float32
	i       []int8
}

// checkShape refuses a negative dimension (ErrShape) or more than
// MaxTensorElems elements (ErrTooLarge), before anything is allocated.
func checkShape(h, w, d int) error {
	if h < 0 || w < 0 || d < 0 {
		return fmt.Errorf("%w: %dx%dx%d", ErrShape, h, w, d)
	}
	if int64(h)*int64(w)*int64(d) > MaxTensorElems {
		return fmt.Errorf("%w: %dx%dx%d", ErrTooLarge, h, w, d)
	}
	return nil
}

func newTensor(h, w, d int, isInt bool) (*tensor, error) {
	if err := checkShape(h, w, d); err != nil {
		return nil, err
	}
	return alloc(h, w, d, isInt), nil
}

// alloc makes a zero tensor of a shape already known to be valid and within
// MaxTensorElems: one no larger than a tensor that was itself accepted (a
// pool or a reconfiguration of it), or one whose size the caller checked.
func alloc(h, w, d int, isInt bool) *tensor {
	t := &tensor{h: h, w: w, d: d, isInt: isInt}
	if isInt {
		t.i = make([]int8, h*w*d)
	} else {
		t.f = make([]float32, h*w*d)
	}
	return t
}

func (t *tensor) steps() int { return t.h * t.w }

func (t *tensor) fs(s int) []float32 { return t.f[s*t.d : (s+1)*t.d] }
func (t *tensor) is(s int) []int8    { return t.i[s*t.d : (s+1)*t.d] }

func (t *tensor) toFloat() *tensor {
	if !t.isInt {
		return t
	}
	o := &tensor{h: t.h, w: t.w, d: t.d, f: make([]float32, len(t.i))}
	for k, v := range t.i {
		o.f[k] = float32(v) / 127
	}
	return o
}

func (t *tensor) toInt() *tensor {
	if t.isInt {
		return t
	}
	o := &tensor{h: t.h, w: t.w, d: t.d, isInt: true, i: make([]int8, len(t.f))}
	floatToInt8(o.i, t.f)
	return o
}

// copyStep copies the first n features of step ss of src into dst at step ds
// feature offset off. Both tensors have the same element type.
func (t *tensor) copyStep(ds, off, n int, src *tensor, ss int) {
	if t.isInt {
		copy(t.i[ds*t.d+off:ds*t.d+off+n], src.i[ss*src.d:ss*src.d+n])
	} else {
		copy(t.f[ds*t.d+off:ds*t.d+off+n], src.f[ss*src.d:ss*src.d+n])
	}
}

// randomize fills n features of step s at offset off from rng.
func (t *tensor) randomize(s, off, n int, rng *tRand) {
	if t.isInt {
		d := t.i[s*t.d+off : s*t.d+off+n]
		for k := range d {
			d[k] = int8(intCastRoundedD(rng.signedRand(127)))
		}
		return
	}
	d := t.f[s*t.d+off : s*t.d+off+n]
	for k := range d {
		d[k] = float32(rng.signedRand(1))
	}
}

// reverseX returns a copy with each row reversed (CopyWithXReversal).
func (t *tensor) reverseX() *tensor {
	o := &tensor{h: t.h, w: t.w, d: t.d, isInt: t.isInt}
	if t.isInt {
		o.i = make([]int8, len(t.i))
	} else {
		o.f = make([]float32, len(t.f))
	}
	for y := 0; y < t.h; y++ {
		for x := 0; x < t.w; x++ {
			o.copyStep(y*t.w+x, 0, t.d, t, y*t.w+(t.w-1-x))
		}
	}
	return o
}

// reverseY returns a copy with the rows in reverse order (CopyWithYReversal).
func (t *tensor) reverseY() *tensor {
	o := &tensor{h: t.h, w: t.w, d: t.d, isInt: t.isInt}
	if t.isInt {
		o.i = make([]int8, len(t.i))
	} else {
		o.f = make([]float32, len(t.f))
	}
	for y := 0; y < t.h; y++ {
		for x := 0; x < t.w; x++ {
			o.copyStep(y*t.w+x, 0, t.d, t, (t.h-1-y)*t.w+x)
		}
	}
	return o
}

// transposeXY returns a copy with height and width swapped.
func (t *tensor) transposeXY() *tensor {
	o := &tensor{h: t.w, w: t.h, d: t.d, isInt: t.isInt}
	if t.isInt {
		o.i = make([]int8, len(t.i))
	} else {
		o.f = make([]float32, len(t.f))
	}
	for y := 0; y < t.h; y++ {
		for x := 0; x < t.w; x++ {
			o.copyStep(x*o.w+y, 0, t.d, t, y*t.w+x)
		}
	}
	return o
}
