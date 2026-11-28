// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// This file is a Go port of the TFile deserialisation primitives of
// Tesseract (src/ccutil/serialis.h, serialis.cpp), (C) Google Inc., Apache-2.0.

package traineddata

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// Named errors. Every refusal of an untrusted input is one of these (wrapped
// with context), so callers and tests can match them with errors.Is.
var (
	ErrTruncated     = errors.New("traineddata: truncated data")
	ErrBadContainer  = errors.New("traineddata: invalid container")
	ErrBadOffset     = errors.New("traineddata: component offset outside the file")
	ErrBadUnicharset = errors.New("traineddata: invalid unicharset")
	ErrBadRecoder    = errors.New("traineddata: invalid recoder")
	ErrBadNetwork    = errors.New("traineddata: invalid network")
	ErrTooDeep       = errors.New("traineddata: network nesting too deep")
	ErrTooLarge      = errors.New("traineddata: size beyond the supported limit")
	ErrOverflow      = errors.New("traineddata: dimension overflow")
	ErrUnsupported   = errors.New("traineddata: unsupported model feature")
	ErrMissing       = errors.New("traineddata: required component missing")
)

// Limits applied to untrusted input. They mirror the ones Tesseract applies
// (serialis.h, weightmatrix.cpp, matrix.h, plumbing.cpp) and add the depth and
// node-count caps this port needs because it recurses in Go.
const (
	MaxVectorElements = 50_000_000
	MaxStringLen      = 1 << 20
	MaxMatrixDim      = 65535
	MaxMatrixElements = 100_000_000
	MaxPlumbingSize   = 10000
	MaxNetworkDepth   = 16
	MaxNetworkNodes   = 100_000
	MaxCodeLen        = 9
)

// reader is a bounds-checked cursor over a byte slice.
type reader struct {
	b  []byte
	of int
	bo binary.ByteOrder
}

func newReader(b []byte, bigEndian bool) *reader {
	var bo binary.ByteOrder = binary.LittleEndian
	if bigEndian {
		bo = binary.BigEndian
	}
	return &reader{b: b, bo: bo}
}

func (r *reader) remaining() int { return len(r.b) - r.of }

func (r *reader) take(n int) ([]byte, error) {
	if n < 0 || n > r.remaining() {
		return nil, fmt.Errorf("%w: need %d bytes at offset %d, %d remain", ErrTruncated, n, r.of, r.remaining())
	}
	s := r.b[r.of : r.of+n]
	r.of += n
	return s, nil
}

func (r *reader) u8() (uint8, error) {
	s, err := r.take(1)
	if err != nil {
		return 0, err
	}
	return s[0], nil
}

func (r *reader) i8() (int8, error) {
	v, err := r.u8()
	return int8(v), err
}

func (r *reader) u32() (uint32, error) {
	s, err := r.take(4)
	if err != nil {
		return 0, err
	}
	return r.bo.Uint32(s), nil
}

func (r *reader) i32() (int32, error) {
	v, err := r.u32()
	return int32(v), err
}

func (r *reader) i64() (int64, error) {
	s, err := r.take(8)
	if err != nil {
		return 0, err
	}
	return int64(r.bo.Uint64(s)), nil
}

func (r *reader) f32() (float32, error) {
	v, err := r.u32()
	return math.Float32frombits(v), err
}

func (r *reader) f64() (float64, error) {
	s, err := r.take(8)
	if err != nil {
		return 0, err
	}
	return math.Float64frombits(r.bo.Uint64(s)), nil
}

// str reads a uint32 length followed by that many bytes.
func (r *reader) str() (string, error) {
	n, err := r.u32()
	if err != nil {
		return "", err
	}
	if n > MaxStringLen || int64(n) > int64(r.remaining()) {
		return "", fmt.Errorf("%w: string of %d bytes with %d remaining", ErrTooLarge, n, r.remaining())
	}
	s, err := r.take(int(n))
	if err != nil {
		return "", err
	}
	return string(s), nil
}

// vecCount reads a uint32 element count, refusing counts above
// MaxVectorElements or that cannot fit in the remaining bytes.
func (r *reader) vecCount(elemSize int) (int, error) {
	n, err := r.u32()
	if err != nil {
		return 0, err
	}
	if n > MaxVectorElements || int64(n)*int64(elemSize) > int64(r.remaining()) {
		return 0, fmt.Errorf("%w: vector of %d elements with %d bytes remaining", ErrTooLarge, n, r.remaining())
	}
	return int(n), nil
}
