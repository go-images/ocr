// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"math/rand"
	"testing"

	"github.com/go-images/ocr/traineddata"
)

// TestDotIntExact states the bound of the int8dot path against the scalar loop
// it replaced: zero. The sum is an integer, so there is no rounding to bound,
// and the outputs must be equal bit for bit, for the widths of the real
// networks (the LSTM gates and the softmax) and for the odd ones that exercise
// the kernels' tails.
func TestDotIntExact(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	for _, n := range []int{0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200, 256, 257, 511, 1024, 4099} {
		const rows = 5
		cols := n + 1
		w := &traineddata.Weights{Rows: rows, Cols: cols, Int: true, I8: make([]int8, rows*cols), Scales: make([]float32, rows)}
		for i := range w.I8 {
			w.I8[i] = int8(rng.Intn(256) - 128)
		}
		for i := range w.Scales {
			w.Scales[i] = rng.Float32() / 127
		}
		for round := 0; round < 4; round++ {
			u := make([]int8, n)
			for i := range u {
				u[i] = int8(rng.Intn(256) - 128)
				if round == 3 { // the extremes of the product range
					u[i] = -128
					w.I8[i%len(w.I8)] = -128
				}
			}
			got := make([]float32, rows)
			(&matrix{w: w}).dotInt(u, got)
			for r := 0; r < rows; r++ {
				var s int32
				for j, x := range u {
					s += int32(w.I8[r*cols+j]) * int32(x)
				}
				s += int32(w.I8[r*cols+n]) * 127
				if want := float32(s) * w.Scales[r]; got[r] != want {
					t.Fatalf("n=%d row %d round %d: %v, scalar loop %v", n, r, round, got[r], want)
				}
			}
		}
	}
}
