// Copyright 2026 The go-ocr authors. BSD-3-Clause.

//go:build !js

package layout

import "testing"

func TestDefaultMaxPixels(t *testing.T) {
	if DefaultMaxPixels != 1<<26 {
		t.Fatalf("DefaultMaxPixels = %d, want 1<<26", DefaultMaxPixels)
	}
	lim, err := Limits{}.withDefaults()
	if err != nil || lim.MaxPixels != DefaultMaxPixels {
		t.Fatalf("withDefaults: %+v %v", lim, err)
	}
}
