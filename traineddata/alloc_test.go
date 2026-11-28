// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"runtime"
	"testing"
)

// A weight matrix header claims up to 65535x65535 elements; the payload must
// be checked against the bytes that remain BEFORE anything is allocated for it,
// or a 12-byte file asks for gigabytes. Both refusals are ErrTruncated, so only
// the allocation tells the guard apart from the read that would fail after it.
func TestMatrixHeaderAllocatesNothing(t *testing.T) {
	for _, mode := range []byte{128, 128 | 1} {
		b := (&bb{}).u8(mode).u32(60000).u32(60000).b
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		p := &netParser{r: newReader(b, false)}
		w, err := p.parseWeights()
		runtime.ReadMemStats(&after)
		if w != nil {
			t.Errorf("mode %d: a matrix with no payload was accepted", mode)
		}
		wantErr(t, "huge header", err, ErrTruncated)
		if grew := after.TotalAlloc - before.TotalAlloc; grew > 1<<20 {
			t.Errorf("mode %d: parsing a 10-byte header allocated %d bytes", mode, grew)
		}
	}
}
