// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

// The three hostile models of the security review (testdata/review) are
// refused by Parse, each by the error of the check that now stops it.
func reviewModel(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "review", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestReviewModelsAreRefused(t *testing.T) {
	for name, want := range map[string]error{
		"convwrap.traineddata":  ErrOverflow,   // finding 2
		"recoder.traineddata":   ErrBadRecoder, // finding 3
		"zeroclass.traineddata": ErrBadNetwork, // finding 4
	} {
		m, err := Parse(reviewModel(t, name))
		if m != nil {
			t.Errorf("%s: parsed", name)
		}
		wantErr(t, name, err, want)
	}
}

// Finding 2: the half sizes are bounded before the product is taken.
func TestConvolveHalfSizeBound(t *testing.T) {
	conv := func(ni, hx, hy int32) []byte {
		return (&bb{}).hdr(NTConvolve, 0, 0, ni, 0, 0, "c").i32(hx).i32(hy).b
	}
	for _, c := range [][2]int32{{MaxConvolveHalf + 1, 0}, {0, MaxConvolveHalf + 1}, {1240196197, 1239504423}, {math.MaxInt32, math.MaxInt32}} {
		_, err := parseN(conv(3, c[0], c[1]))
		wantErr(t, "convolve half sizes", err, ErrOverflow)
	}
	n, err := parseN(conv(3, MaxConvolveHalf, MaxConvolveHalf))
	if err != nil {
		t.Errorf("convolve at the bound: %v", err)
	} else if n.No != 3*511*511 {
		t.Errorf("convolve at the bound: no=%d", n.No)
	}
	// The widest input depth at the bound still fits the product's check.
	_, err = parseN(conv(math.MaxInt32, MaxConvolveHalf, MaxConvolveHalf))
	wantErr(t, "convolve product", err, ErrOverflow)
}

// Finding 3: one code per unichar, and the count is bounded before it is
// allocated.
func TestRecoderTiedToUnicharset(t *testing.T) {
	// goodUnichars has two characters.
	for name, codes := range map[string][][]int32{
		"more codes than characters":  {{0}, {1}, {0, 1}},
		"fewer codes than characters": {{0}},
	} {
		_, err := Parse(goodFile(TFCompressCharset, recoderBytes(codes...)))
		wantErr(t, name, err, ErrBadRecoder)
	}
	if _, err := Parse(goodFile(TFCompressCharset, twoCodes)); err != nil {
		t.Errorf("one code per character: %v", err)
	}
}

func TestRecoderCodeCount(t *testing.T) {
	codes := make([][]int32, 3)
	for i := range codes {
		codes[i] = []int32{int32(i)}
	}
	b := recoderBytes(codes...)
	_, err := ParseRecoderMax(b, false, 2)
	wantErr(t, "3 codes, at most 2", err, ErrBadRecoder)
	rc, err := ParseRecoderMax(b, false, 3)
	if err != nil || len(rc.Encoder) != 3 {
		t.Errorf("3 codes, at most 3: %v", err)
	}
	// ParseRecoder allows as many codes as the unicharset can have, no more.
	many := make([][]int32, MaxNumClasses+1)
	for i := range many {
		many[i] = []int32{0}
	}
	_, err = ParseRecoder(recoderBytes(many...), false)
	wantErr(t, "more codes than classes", err, ErrBadRecoder)
	if rc, err = ParseRecoder(recoderBytes(many[:MaxNumClasses]...), false); err != nil || len(rc.Encoder) != MaxNumClasses {
		t.Errorf("as many codes as classes: %v", err)
	}
}

// Finding 6: the number of bits of an encoded softmax stops at 31.
func TestEncodedBits(t *testing.T) {
	for no, want := range map[int]int{0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 1 << 30: 30, 1<<30 + 1: 31, math.MaxInt32: 31} {
		if got := encodedBits(no); got != want {
			t.Errorf("encodedBits(%d) = %d; want %d", no, got, want)
		}
	}
	// Never past 31, whatever the argument (a 64-bit int can hold more; MaxInt is
	// the largest int of the platform, so this compiles on 32-bit ones too).
	if got := encodedBits(math.MaxInt); got != 31 {
		t.Errorf("encodedBits(MaxInt) = %d; want 31", got)
	}
}

// Finding 4: an Input's outputs are its depth; a header that says otherwise is
// refused, and one that agrees is read.
func TestInputOutputsMustBeItsDepth(t *testing.T) {
	w := &bb{}
	w.hdr(NTInput, 0, 0, 1, 7, 0, "in")
	_, err := parseN(w.i32(1).i32(2).i32(3).i32(4).i32(5).b)
	wantErr(t, "input no 7, depth 4", err, ErrBadNetwork)
	n, err := parseN(inputNode(1, 7).b)
	wantOK(t, "input no 7, depth 7", err)
	if n == nil || n.No != 7 || n.Shape.Depth != 7 {
		t.Errorf("input node: %+v", n)
	}
}

// Round 2: the Maxpool and Reconfig scales are bounded before they are
// multiplied (ni=5, xs=1920003774, ys=1921532064 used to wrap an int64).
func TestScaleBound(t *testing.T) {
	for _, typ := range []NetType{NTMaxpool, NTReconfig} {
		sc := func(ni, xs, ys int32) []byte {
			return (&bb{}).hdr(typ, 0, 0, ni, 0, 0, "s").i32(xs).i32(ys).b
		}
		for _, c := range [][2]int32{{MaxScale + 1, 1}, {1, MaxScale + 1}, {1920003774, 1921532064}, {math.MaxInt32, math.MaxInt32}} {
			_, err := parseN(sc(5, c[0], c[1]))
			wantErr(t, typ.String()+" scale", err, ErrOverflow)
		}
		n, err := parseN(sc(5, MaxScale, MaxScale))
		if err != nil {
			t.Errorf("%v at the bound: %v", typ, err)
		} else if typ == NTReconfig && n.No != 5*MaxScale*MaxScale {
			t.Errorf("reconfig no=%d", n.No)
		}
	}
}
