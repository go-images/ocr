// Copyright 2026 The go-ocr authors. BSD-3-Clause.

//go:build !js

package layout

// DefaultMaxPixels is the default page limit, width x height: 64 megapixels. On
// js/wasm it is 1<<24 (16 megapixels), see maxpixels_js.go.
const DefaultMaxPixels = 1 << 26
