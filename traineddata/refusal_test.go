// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

func wantErr(t *testing.T, name string, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Errorf("%s: got %v, want %v", name, err, want)
	}
}

func wantOK(t *testing.T, name string, err error) {
	t.Helper()
	if err != nil {
		t.Errorf("%s: unexpected %v", name, err)
	}
}

// rawContainer writes a count, an offset table and total bytes in all.
func rawContainer(be bool, n uint32, offs []int64, total int) []byte {
	var bo binary.AppendByteOrder = binary.LittleEndian
	if be {
		bo = binary.BigEndian
	}
	b := bo.AppendUint32(nil, n)
	for _, o := range offs {
		b = bo.AppendUint64(b, uint64(o))
	}
	for len(b) < total {
		b = append(b, 0)
	}
	return b
}

func TestContainerBoundaries(t *testing.T) {
	// Fewer than four bytes: no count.
	for _, n := range []int{0, 3} {
		_, err := ParseContainer(make([]byte, n))
		wantErr(t, fmt.Sprintf("%d bytes", n), err, ErrBadContainer)
	}
	// Exactly four bytes: a count of zero entries.
	_, err := ParseContainer(make([]byte, 4))
	wantErr(t, "zero entries", err, ErrBadContainer)

	// The offset table must fit: one entry needs 12 bytes.
	_, err = ParseContainer(rawContainer(false, 1, nil, 11))
	wantErr(t, "11 bytes for 1 entry", err, ErrTruncated)
	f, err := ParseContainer(rawContainer(false, 1, []int64{-1}, 12))
	wantOK(t, "12 bytes for 1 entry", err)
	if f != nil {
		if f.BigEndian {
			t.Error("little-endian container read as big-endian")
		}
		if _, ok := f.Component(0); ok {
			t.Error("negative offset reported present")
		}
	}

	// The slot cap: 1000 is accepted in either byte order, 1001 in neither.
	for _, be := range []bool{false, true} {
		offs := make([]int64, 1000)
		for i := range offs {
			offs[i] = -1
		}
		f, err := ParseContainer(rawContainer(be, 1000, offs, 4+8*1000))
		wantOK(t, fmt.Sprintf("1000 slots be=%v", be), err)
		if f != nil && f.BigEndian != be {
			t.Errorf("BigEndian = %v, want %v", f.BigEndian, be)
		}
		_, err = ParseContainer(rawContainer(be, 1001, make([]int64, 1001), 4+8*1001))
		wantErr(t, fmt.Sprintf("1001 slots be=%v", be), err, ErrBadContainer)
	}
	// Garbage in both byte orders.
	_, err = ParseContainer([]byte{0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0})
	wantErr(t, "huge count", err, ErrBadContainer)
}

func TestContainerOffsets(t *testing.T) {
	// offset 0 is a real offset (only negatives mean absent): the component
	// spans the whole file.
	f, err := ParseContainer(rawContainer(false, 1, []int64{0}, 20))
	wantOK(t, "offset 0", err)
	if f != nil {
		if c, ok := f.Component(0); !ok || len(c) != 20 {
			t.Errorf("offset 0 component: ok=%v len=%d", ok, len(c))
		}
	}
	// An offset equal to the file size is an empty component.
	f, err = ParseContainer(rawContainer(false, 1, []int64{12}, 12))
	wantOK(t, "offset == size", err)
	if f != nil {
		if c, ok := f.Component(0); !ok || len(c) != 0 {
			t.Errorf("empty component: ok=%v len=%d", ok, len(c))
		}
	}
	// One past the size is refused.
	_, err = ParseContainer(rawContainer(false, 1, []int64{13}, 12))
	wantErr(t, "offset size+1", err, ErrBadOffset)

	// Components end where the next present one starts.
	f, err = ParseContainer(rawContainer(false, 3, []int64{28, -1, 30}, 32))
	wantOK(t, "adjacent", err)
	if f != nil {
		if c, _ := f.Component(0); len(c) != 2 {
			t.Errorf("component 0 has %d bytes, want 2", len(c))
		}
		if c, _ := f.Component(2); len(c) != 2 {
			t.Errorf("component 2 has %d bytes, want 2", len(c))
		}
		if _, ok := f.Component(1); ok {
			t.Error("component 1 present")
		}
	}
	// Equal offsets: the first component is empty.
	f, err = ParseContainer(rawContainer(false, 2, []int64{20, 20}, 22))
	wantOK(t, "equal offsets", err)
	if f != nil {
		if c, _ := f.Component(0); len(c) != 0 {
			t.Errorf("component 0 has %d bytes, want 0", len(c))
		}
	}
	// A later offset below an earlier one: the component would end before it
	// starts.
	_, err = ParseContainer(rawContainer(false, 2, []int64{21, 20}, 22))
	wantErr(t, "decreasing", err, ErrBadOffset)

	// More entries than components: the extras are not stored but still end
	// the last component, and one past the end of the file is refused.
	offs := make([]int64, 25)
	for i := range offs {
		offs[i] = -1
	}
	hdr := 4 + 8*25
	offs[0] = int64(hdr)
	offs[24] = int64(hdr + 1)
	f, err = ParseContainer(rawContainer(false, 25, offs, hdr+2))
	wantOK(t, "25 entries", err)
	if f != nil {
		if c, _ := f.Component(0); len(c) != 1 {
			t.Errorf("component 0 has %d bytes, want 1", len(c))
		}
	}
	offs[24] = int64(hdr + 3)
	_, err = ParseContainer(rawContainer(false, 25, offs, hdr+2))
	wantErr(t, "extra entry past the end", err, ErrBadOffset)

	// An entry exactly NumComponents is not a component: reading it would
	// index past the array.
	offs[24] = int64(hdr)
	offs[0] = -1
	f, err = ParseContainer(rawContainer(false, 25, offs, hdr+2))
	wantOK(t, "entry 24 present", err)
	if f != nil {
		if _, ok := f.Component(NumComponents); ok {
			t.Error("component 24 reported")
		}
	}
}

func TestComponentBounds(t *testing.T) {
	f := &File{}
	f.present[NumComponents-1] = true
	f.comps[NumComponents-1] = []byte{1}
	if c, ok := f.Component(NumComponents - 1); !ok || len(c) != 1 {
		t.Error("last component not returned")
	}
	if _, ok := f.Component(NumComponents); ok {
		t.Error("component NumComponents reported")
	}
	if _, ok := f.Component(-1); ok {
		t.Error("component -1 reported")
	}
	if _, ok := f.Component(0); ok {
		t.Error("absent component reported")
	}
}

func TestReaderBounds(t *testing.T) {
	if _, err := newReader([]byte{1, 2, 3}, false).take(-1); !errors.Is(err, ErrTruncated) {
		t.Errorf("take(-1): %v", err)
	}
	if _, err := newReader([]byte{1, 2, 3}, false).take(4); !errors.Is(err, ErrTruncated) {
		t.Errorf("take(4): %v", err)
	}
	r := newReader([]byte{1, 2, 3}, false)
	if s, err := r.take(3); err != nil || len(s) != 3 {
		t.Errorf("take(3): %v %v", s, err)
	}
	if s, err := r.take(0); err != nil || len(s) != 0 {
		t.Errorf("take(0) at end: %v %v", s, err)
	}
	if _, err := r.take(1); !errors.Is(err, ErrTruncated) {
		t.Errorf("take past end: %v", err)
	}
	if _, err := r.take(0); !errors.Is(err, ErrTruncated) {
		t.Errorf("sticky error not kept: %v", err)
	}
	for _, f := range []struct {
		name string
		n    int
		call func(*reader) error
	}{
		{"u8", 1, func(r *reader) error { _, err := r.u8(); return err }},
		{"i8", 1, func(r *reader) error { _, err := r.i8(); return err }},
		{"u32", 4, func(r *reader) error { _, err := r.u32(); return err }},
		{"i32", 4, func(r *reader) error { _, err := r.i32(); return err }},
		{"i64", 8, func(r *reader) error { _, err := r.i64(); return err }},
		{"f32", 4, func(r *reader) error { _, err := r.f32(); return err }},
		{"f64", 8, func(r *reader) error { _, err := r.f64(); return err }},
	} {
		wantErr(t, f.name+" short", f.call(newReader(make([]byte, f.n-1), false)), ErrTruncated)
		wantOK(t, f.name+" exact", f.call(newReader(make([]byte, f.n), false)))
	}
	// Byte order is honoured.
	rb := newReader([]byte{0, 0, 0, 1}, true)
	if v, _ := rb.u32(); v != 1 {
		t.Errorf("big-endian u32 = %d", v)
	}
	if v, _ := newReader([]byte{1, 0, 0, 0}, false).u32(); v != 1 {
		t.Errorf("little-endian u32 = %d", v)
	}
	if v, _ := newReader([]byte{0xff, 0xff, 0xff, 0xff}, false).i32(); v != -1 {
		t.Errorf("i32 = %d", v)
	}
	if v, _ := newReader([]byte{0xff}, false).i8(); v != -1 {
		t.Errorf("i8 = %d", v)
	}
	if v, _ := newReader((&bb{}).f64(2.5).b, false).f64(); v != 2.5 {
		t.Errorf("f64 = %v", v)
	}
	if v, _ := newReader((&bb{}).i32(7).raw(make([]byte, 4)).b, false).i64(); v != 7 {
		t.Errorf("i64 = %v", v)
	}
	if v, _ := newReader((&bb{}).u32(math.Float32bits(1.5)).b, false).f32(); v != 1.5 {
		t.Errorf("f32 = %v", v)
	}
}

func TestReaderStr(t *testing.T) {
	wantErr(t, "no length", func() error { _, err := newReader(nil, false).str(); return err }(), ErrTruncated)
	// Length equal to what remains is fine, one more is refused.
	s, err := newReader((&bb{}).u32(3).raw([]byte("abc")).b, false).str()
	if err != nil || s != "abc" {
		t.Errorf("exact string: %q %v", s, err)
	}
	_, err = newReader((&bb{}).u32(4).raw([]byte("abc")).b, false).str()
	wantErr(t, "string past the end", err, ErrTooLarge)
	// The cap: MaxStringLen is accepted, one more refused even when the bytes
	// are there.
	big := (&bb{}).u32(MaxStringLen).raw(make([]byte, MaxStringLen)).b
	s, err = newReader(big, false).str()
	if err != nil || len(s) != MaxStringLen {
		t.Errorf("MaxStringLen string: len %d err %v", len(s), err)
	}
	big = (&bb{}).u32(MaxStringLen + 1).raw(make([]byte, MaxStringLen+1)).b
	_, err = newReader(big, false).str()
	wantErr(t, "over MaxStringLen", err, ErrTooLarge)
}

func TestReaderVecCount(t *testing.T) {
	wantErr(t, "no count", func() error { _, err := newReader(nil, false).vecCount(1); return err }(), ErrTruncated)
	// n*size == remaining is fine, one byte less is refused.
	n, err := newReader((&bb{}).u32(2).raw(make([]byte, 8)).b, false).vecCount(4)
	if err != nil || n != 2 {
		t.Errorf("exact vector: %d %v", n, err)
	}
	_, err = newReader((&bb{}).u32(2).raw(make([]byte, 7)).b, false).vecCount(4)
	wantErr(t, "short vector", err, ErrTooLarge)
	// The element cap applies on its own (element size 0 never runs out of
	// bytes).
	n, err = newReader((&bb{}).u32(MaxVectorElements).b, false).vecCount(0)
	if err != nil || n != MaxVectorElements {
		t.Errorf("MaxVectorElements: %d %v", n, err)
	}
	_, err = newReader((&bb{}).u32(MaxVectorElements+1).b, false).vecCount(0)
	wantErr(t, "over MaxVectorElements", err, ErrTooLarge)
	// 32-bit products do not wrap.
	_, err = newReader((&bb{}).u32(0xffffffff).raw(make([]byte, 16)).b, false).vecCount(9)
	wantErr(t, "huge count", err, ErrTooLarge)
}

func TestUnicharsetBoundaries(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want error // nil: must parse
	}{
		{"empty", "", ErrBadUnicharset},
		{"count one ok", "1\nNULL 0", nil},
		{"count zero", "0\n", ErrBadUnicharset},
		{"count negative", "-1\nNULL 0\n", ErrBadUnicharset},
		{"count text", "x\n", ErrBadUnicharset},
		{"count blank", "\nNULL 0\n", ErrBadUnicharset},
		{"count padded", " 1 \nNULL 0", nil},
		{"lines == count", "2\nNULL 0\na 0", nil},
		{"lines == count-1", "2\nNULL 0", ErrBadUnicharset},
		{"one field", "1\nNULL\n", ErrBadUnicharset},
		{"two fields", "1\nNULL 0\n", nil},
		{"no fields", "1\n\n", ErrBadUnicharset},
		{"invalid utf8", "1\n\xff 0\n", ErrBadUnicharset},
		{"valid utf8", "1\né 0\n", nil},
		{"duplicate", "2\na 0\na 0\n", ErrBadUnicharset},
		{"props not hex", "1\na zz\n", ErrBadUnicharset},
		{"props max 32 bit", "1\na ffffffff\n", nil},
		{"props over 32 bit", "1\na 100000000\n", ErrBadUnicharset},
		{"props empty-ish", "1\na -1\n", ErrBadUnicharset},
		{"extra lines ignored", "1\na 0\nb 0\nb 0\n", nil},
	}
	for _, c := range cases {
		_, err := ParseUnicharset([]byte(c.in))
		if c.want == nil {
			wantOK(t, c.name, err)
		} else {
			wantErr(t, c.name, err, c.want)
		}
	}
	// "NULL" is the space character; a duplicate NULL is refused.
	u, err := ParseUnicharset([]byte("2\nNULL 0\nb 0\n"))
	if err != nil || u.Unichar[0] != " " || u.Size() != 2 {
		t.Errorf("NULL: %+v %v", u, err)
	}
	_, err = ParseUnicharset([]byte("2\nNULL 0\nNULL 0\n"))
	wantErr(t, "duplicate NULL", err, ErrBadUnicharset)
}

func TestUnicharsetNormedField(t *testing.T) {
	// Fields are: ch props metrics script other_case direction mirror normed,
	// so the normed text is the eighth.
	u, err := ParseUnicharset([]byte("2\na 0 m s o d mi N\nb 0 m s o d mi\n"))
	if err != nil {
		t.Fatal(err)
	}
	if u.Normed[0] != "N" || u.Normed[1] != "b" {
		t.Errorf("normed = %q", u.Normed)
	}
}

func TestUnicharsetCap(t *testing.T) {
	build := func(n int) []byte {
		var sb strings.Builder
		fmt.Fprintf(&sb, "%d\n", n)
		for i := 0; i < n; i++ {
			fmt.Fprintf(&sb, "u%d 0\n", i)
		}
		return []byte(sb.String())
	}
	u, err := ParseUnicharset(build(MaxNumClasses))
	if err != nil || u.Size() != MaxNumClasses {
		t.Errorf("MaxNumClasses: %v", err)
	}
	_, err = ParseUnicharset(build(MaxNumClasses + 1))
	wantErr(t, "over MaxNumClasses", err, ErrBadUnicharset)
}

func TestTruncate(t *testing.T) {
	for _, c := range []struct {
		in   string
		n    int
		want string
	}{{"abcd", 3, "abc"}, {"abc", 3, "abc"}, {"ab", 3, "ab"}, {"", 3, ""}} {
		if got := truncate(c.in, c.n); got != c.want {
			t.Errorf("truncate(%q,%d) = %q", c.in, c.n, got)
		}
	}
}

func TestRecoderBoundaries(t *testing.T) {
	wantErr(t, "no count", func() error { _, err := ParseRecoder(nil, false); return err }(), ErrBadRecoder)

	// Code length 9 is allowed, 10 refused.
	nine := recoderBytes([]int32{1, 2, 3, 4, 5, 6, 7, 8, 9})
	rc, err := ParseRecoder(nine, false)
	wantOK(t, "length 9", err)
	if rc != nil && (rc.Encoder[0].Len != 9 || rc.CodeRange != 10) {
		t.Errorf("length 9: len %d range %d", rc.Encoder[0].Len, rc.CodeRange)
	}
	_, err = ParseRecoder((&bb{}).u32(1).i8(0).u32(10).raw(make([]byte, 40)).b, false)
	wantErr(t, "length 10", err, ErrBadRecoder)

	// Code values: 0 and 0xFFFE are fine, -1 and 0xFFFF refused.
	for _, v := range []int32{0, 0xFFFE} {
		_, err = ParseRecoder(recoderBytes([]int32{v}), false)
		wantOK(t, fmt.Sprintf("value %d", v), err)
	}
	for _, v := range []int32{-1, 0xFFFF, math.MaxInt32} {
		_, err = ParseRecoder(recoderBytes([]int32{v}), false)
		wantErr(t, fmt.Sprintf("value %d", v), err, ErrBadRecoder)
	}

	// Truncation at every point is an ErrBadRecoder.
	full := recoderBytes([]int32{1, 2}, []int32{3})
	for n := 0; n < len(full); n++ {
		_, err := ParseRecoder(full[:n], false)
		wantErr(t, fmt.Sprintf("truncated at %d", n), err, ErrBadRecoder)
	}
	// An element is at least 5 bytes (an empty code): a count that cannot fit
	// that is refused, one that exactly fits parses.
	_, err = ParseRecoder(recoderBytes(nil, nil), false)
	wantOK(t, "two empty codes", err)
	_, err = ParseRecoder(recoderBytes(nil, nil)[:13], false)
	wantErr(t, "two empty codes, 9 bytes", err, ErrBadRecoder)

	// Derived tables.
	rc, err = ParseRecoder(recoderBytes([]int32{5}, []int32{1, 2}, nil, []int32{0}), false)
	if err != nil {
		t.Fatal(err)
	}
	if rc.CodeRange != 6 {
		t.Errorf("CodeRange = %d", rc.CodeRange)
	}
	for _, c := range []struct {
		v    []int32
		want int
	}{
		{[]int32{5}, 0}, {[]int32{1, 2}, 1}, {[]int32{0}, 3},
		{[]int32{1}, InvalidUnichar}, {[]int32{2, 1}, InvalidUnichar},
		{nil, InvalidUnichar}, {make([]int32, MaxCodeLen+1), InvalidUnichar},
	} {
		if got := rc.Decode(c.v); got != c.want {
			t.Errorf("Decode(%v) = %d, want %d", c.v, got, c.want)
		}
	}
	// A length-9 code decodes; ten values never do.
	nineRc, _ := ParseRecoder(nine, false)
	if got := nineRc.Decode([]int32{1, 2, 3, 4, 5, 6, 7, 8, 9}); got != 0 {
		t.Errorf("Decode(9 values) = %d", got)
	}
	for label, want := range map[int32]bool{-1: false, 0: true, 1: true, 2: false, 5: true, 6: false, 99: false} {
		if got := rc.IsValidFirstCode(label); got != want {
			t.Errorf("IsValidFirstCode(%d) = %v, want %v", label, got, want)
		}
	}
	// A code whose first label is 0 only counts when its length is positive.
	empty, _ := ParseRecoder(recoderBytes(nil), false)
	if empty.IsValidFirstCode(0) {
		t.Error("empty code made label 0 valid")
	}
	for id, want := range map[int]bool{-1: false, 0: true, 3: true, 4: false} {
		_, ok := rc.Encode(id)
		if ok != want {
			t.Errorf("Encode(%d) ok = %v, want %v", id, ok, want)
		}
	}
	if c, _ := rc.Encode(1); c.Len != 2 || c.V[0] != 1 || c.V[1] != 2 {
		t.Errorf("Encode(1) = %+v", c)
	}
	// Big-endian recoders.
	be := (&bb{}).raw([]byte{0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 7}).b
	rc, err = ParseRecoder(be, true)
	if err != nil || rc.CodeRange != 8 {
		t.Errorf("big-endian recoder: %v", err)
	}
}

func TestPassThroughRecoder(t *testing.T) {
	rc := PassThroughRecoder(3)
	if rc.CodeRange != 3 || len(rc.Encoder) != 3 {
		t.Fatalf("range %d encoder %d", rc.CodeRange, len(rc.Encoder))
	}
	for i := 0; i < 3; i++ {
		if got := rc.Decode([]int32{int32(i)}); got != i {
			t.Errorf("Decode(%d) = %d", i, got)
		}
		if !rc.IsValidFirstCode(int32(i)) {
			t.Errorf("label %d not valid", i)
		}
	}
	if rc.IsValidFirstCode(3) || rc.Decode([]int32{3}) != InvalidUnichar {
		t.Error("label 3 accepted")
	}
}
