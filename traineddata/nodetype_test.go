// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import "testing"

// A layer whose type cannot be read is refused as ErrBadNetwork at the type,
// not carried on with as NTNone through a header that happens to be complete
// (which would end as ErrUnsupported, or as a node).
func TestNodeRefusesUnreadableType(t *testing.T) {
	rest := (&bb{}).i8(0).i8(0).i32(0).i32(1).i32(1).i32(0).str("x").b // a complete header
	for name, head := range map[string][]byte{
		"bad code": {127},
		"bad name": (&bb{}).i8(0).str("Bogus").b,
	} {
		_, err := parseN(append(append([]byte{}, head...), rest...))
		wantErr(t, name, err, ErrBadNetwork)
	}
}
