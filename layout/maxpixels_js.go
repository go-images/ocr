// Copyright 2026 The go-ocr authors. BSD-3-Clause.

//go:build js

package layout

// DefaultMaxPixels is the default page limit, width x height, on js/wasm: 16
// megapixels (a 4000x4000 page; an A4 scan at 300 dpi is 8.7), where the other
// platforms allow 64. A wasm module's memory is the browser tab's, and the
// layout holds about four bytes per pixel at its peak, so a page at the larger
// limit would be refused by the engine, not by an error of ours. A caller with
// room to spare sets Limits.MaxPixels.
const DefaultMaxPixels = 1 << 24
