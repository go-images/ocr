// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of src/lstm/functions.h and TRand (src/ccutil/helpers.h:72),
// (C) Google Inc., Apache-2.0.

package lstm

import "math"

const (
	tableSize   = 4096
	scaleFactor = float32(256)
	stateClip   = 100 // kStateClip, lstm.cpp
	maxSoftmax  = 86
)

// The lookup tables of functions.cpp are tanh(i/256) and 1/(1+exp(-i/256)),
// i in [0, 4096), rounded to float32.
var tanhTable, logisticTable = func() (t, l [tableSize]float32) {
	for i := range t {
		x := float64(i) / 256
		t[i] = float32(math.Tanh(x))
		l[i] = float32(1 / (1 + math.Exp(-x)))
	}
	return
}()

func tanh(x float32) float32 {
	if x < 0 {
		return -tanh(-x)
	}
	if x >= (tableSize-1)/scaleFactor {
		return 1
	}
	x *= scaleFactor
	i := uint32(x)
	t0, t1 := tanhTable[i], tanhTable[i+1]
	return t0 + (t1-t0)*(x-float32(i))
}

func logistic(x float32) float32 {
	if x < 0 {
		return 1 - logistic(-x)
	}
	if x >= (tableSize-1)/scaleFactor {
		return 1
	}
	x *= scaleFactor
	i := uint32(x)
	l0, l1 := logisticTable[i], logisticTable[i+1]
	return l0 + (l1-l0)*(x-float32(i))
}

func relu(x float32) float32 {
	if x <= 0 {
		return 0
	}
	return x
}

func clipF(x float32) float32 {
	if x <= 0 {
		return 0
	}
	if x >= 1 {
		return 1
	}
	return x
}

func clipG(x float32) float32 {
	if x <= -1 {
		return -1
	}
	if x >= 1 {
		return 1
	}
	return x
}

// softmaxInPlace is SoftmaxInPlace (functions.h:213).
func softmaxInPlace(v []float32) {
	if len(v) == 0 {
		return
	}
	mx := v[0]
	for _, x := range v[1:] {
		if x > mx {
			mx = x
		}
	}
	var total float32
	for i, x := range v {
		p := x - mx
		if p < -maxSoftmax {
			p = -maxSoftmax
		}
		if p > 0 {
			p = 0
		}
		e := float32(math.Exp(float64(p)))
		total += e
		v[i] = e
	}
	if total > 0 {
		for i := range v {
			v[i] /= total
		}
	}
}

// intCastRounded is IntCastRounded (helpers.h:193): round half away from 0.
func intCastRounded(x float32) int {
	if x >= 0 {
		return int(x + 0.5)
	}
	return -int(-x + 0.5)
}

func intCastRoundedD(x float64) int {
	if x >= 0 {
		return int(x + 0.5)
	}
	return -int(-x + 0.5)
}

// floatToInt8 is FloatToInt8VectorGeneric (simddetect.cpp:229).
func floatToInt8(dst []int8, src []float32) {
	for i, x := range src {
		v := x * 127
		if v > 127 {
			v = 127
		}
		if v < -127 {
			v = -127
		}
		dst[i] = int8(intCastRounded(v))
	}
}

// tRand is TRand (helpers.h:72), a 64-bit LCG.
type tRand struct{ seed uint64 }

func (r *tRand) intRand() int32 {
	r.seed = r.seed*6364136223846793005 + 1442695040888963407
	return int32(r.seed >> 33)
}

// signedRand returns a value in [-rng, rng].
func (r *tRand) signedRand(rng float64) float64 {
	return rng*2.0*float64(r.intRand())/math.MaxInt32 - rng
}
