// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"errors"
	"fmt"
	"testing"
)

// twoCodes is a recoder with codes {0} and {1}.
var twoCodes = recoderBytes([]int32{0}, []int32{1})

func TestParseGood(t *testing.T) {
	// Without the compress flag the recoder component is ignored and replaced.
	m, err := Parse(goodFile(0, nil))
	if err != nil {
		t.Fatal(err)
	}
	if !m.IsRecoding() || m.TrainingFlags&TFCompressCharset == 0 {
		t.Error("pass-through model not marked as recoding")
	}
	if m.Recoder.CodeRange != 2 || m.Net.No != 2 || m.NullChar != 0 || m.NetworkSpec != "[1,0,0,1 O1c2]" {
		t.Errorf("model: %+v", m)
	}
	if m.Unicharset.Size() != 2 {
		t.Errorf("unicharset size %d", m.Unicharset.Size())
	}
	// With it, the stored recoder is read.
	m, err = Parse(goodFile(TFCompressCharset, twoCodes))
	if err != nil {
		t.Fatal(err)
	}
	if m.Recoder.CodeRange != 2 || !m.IsRecoding() {
		t.Errorf("recoding model: %+v", m.Recoder)
	}
	// Other flags do not mean recoding.
	if (&Model{TrainingFlags: TFIntMode}).IsRecoding() {
		t.Error("int mode read as recoding")
	}
}

func TestParseMissing(t *testing.T) {
	full := map[int][]byte{
		CompLSTM:        goodLSTMComponent(0, 0),
		CompLSTMUnichar: goodUnichars,
		CompLSTMRecoder: twoCodes,
	}
	for _, drop := range []int{CompLSTM, CompLSTMUnichar, CompLSTMRecoder} {
		c := map[int][]byte{}
		for k, v := range full {
			if k != drop {
				c[k] = v
			}
		}
		_, err := Parse(container(24, c))
		wantErr(t, fmt.Sprintf("without component %d", drop), err, ErrMissing)
	}
}

func TestParseFileSize(t *testing.T) {
	// A file of exactly MaxFileSize reaches the container parser; one byte
	// more is refused before anything else looks at it.
	b := make([]byte, MaxFileSize+1)
	_, err := Parse(b)
	wantErr(t, "over MaxFileSize", err, ErrTooLarge)
	_, err = Parse(b[:MaxFileSize])
	wantErr(t, "MaxFileSize", err, ErrBadContainer)
	_, err = Parse([]byte{1})
	wantErr(t, "tiny", err, ErrBadContainer)
}

func TestParseNullChar(t *testing.T) {
	file := func(nc int32) []byte {
		return container(24, map[int][]byte{
			CompLSTM:        goodLSTMComponent(nc, 0),
			CompLSTMUnichar: goodUnichars,
			CompLSTMRecoder: twoCodes,
		})
	}
	for _, nc := range []int32{0, 1} {
		m, err := Parse(file(nc))
		if err != nil || m.NullChar != int(nc) {
			t.Errorf("null char %d: %v", nc, err)
		}
	}
	for _, nc := range []int32{-1, 2, 3} {
		_, err := Parse(file(nc))
		wantErr(t, fmt.Sprintf("null char %d", nc), err, ErrBadNetwork)
	}
}

func TestParseTruncatedLSTM(t *testing.T) {
	full := goodLSTMComponent(0, 0)
	for n := 0; n < len(full); n++ {
		_, err := Parse(container(24, map[int][]byte{
			CompLSTM:        full[:n],
			CompLSTMUnichar: goodUnichars,
			CompLSTMRecoder: twoCodes,
		}))
		if err == nil {
			t.Errorf("LSTM component truncated at %d accepted", n)
		} else if !errors.Is(err, ErrTruncated) && !errors.Is(err, ErrTooLarge) {
			t.Errorf("LSTM component truncated at %d: %v", n, err)
		}
	}
}

func TestParseLSTMFields(t *testing.T) {
	// SampleIteration is the third int after the spec, TrainingFlags the first.
	net := seriesOf(inputNode(0, 1), fcNode(NTSoftmax, 1, 2))
	w := &bb{b: net.b}
	w.str("spec").i32(0).i32(11).i32(22).i32(1).u32(0).u32(0).u32(0)
	m, err := parseLSTMComponent(w.b, false)
	if err != nil {
		t.Fatal(err)
	}
	if m.NetworkSpec != "spec" || m.SampleIteration != 22 || m.NullChar != 1 || m.TrainingFlags != 0 {
		t.Errorf("fields: %+v", m)
	}
	w = &bb{b: net.b}
	w.str("spec").i32(77).i32(11).i32(22).i32(0).u32(0).u32(0).u32(0)
	if m, err = parseLSTMComponent(w.b, false); err != nil || m.TrainingFlags != 77 {
		t.Errorf("flags: %+v %v", m, err)
	}
	// A bare layer cannot be a model; a plumbing layer that is not a Series or
	// Parallel can.
	leaf := (&bb{b: fcNode(NTSoftmax, 1, 2).b}).str("s").i32(0).i32(0).i32(0).i32(0).u32(0).u32(0).u32(0)
	_, err = parseLSTMComponent(leaf.b, false)
	wantErr(t, "bare layer", err, ErrBadNetwork)
	rev := (&bb{b: plumbingOf(NTXReversed, 0, 0, 0, fcNode(NTSoftmax, 1, 2)).b}).str("s").i32(0).i32(0).i32(0).i32(0).u32(0).u32(0).u32(0)
	if _, err = parseLSTMComponent(rev.b, false); err != nil {
		t.Errorf("reversed top layer: %v", err)
	}
	par := (&bb{b: plumbingOf(NTParallel, 0, 1, 0, fcNode(NTSoftmax, 1, 2)).b}).str("s").i32(0).i32(0).i32(0).i32(0).u32(0).u32(0).u32(0)
	if _, err = parseLSTMComponent(par.b, false); err != nil {
		t.Errorf("parallel top layer: %v", err)
	}
	// The network error comes before anything after it is read.
	_, err = parseLSTMComponent(nil, false)
	wantErr(t, "empty", err, ErrTruncated)
}

func TestParseRecoding(t *testing.T) {
	flags := int32(TFCompressCharset)
	cases := []struct {
		name string
		rec  []byte
		want error
	}{
		{"ok", twoCodes, nil},
		{"space is code {0} among more", recoderBytes([]int32{0, 1}, []int32{1}), nil},
		{"no codes", recoderBytes(), ErrBadRecoder},
		{"empty space code", recoderBytes(nil, []int32{1}), ErrBadRecoder},
		{"space not label 0", recoderBytes([]int32{1}, []int32{0}), ErrBadRecoder},
		{"code range above outputs", recoderBytes([]int32{0}, []int32{2}), ErrBadRecoder},
		{"code range at outputs", recoderBytes([]int32{0}, []int32{1}), nil},
		{"garbage", []byte{9}, ErrBadRecoder},
	}
	for _, c := range cases {
		_, err := Parse(goodFile(flags, c.rec))
		if c.want == nil {
			wantOK(t, c.name, err)
		} else {
			wantErr(t, c.name, err, c.want)
		}
	}
	// A broken unicharset is reported as such.
	bad := container(24, map[int][]byte{
		CompLSTM:        goodLSTMComponent(0, 0),
		CompLSTMUnichar: []byte("zz\n"),
		CompLSTMRecoder: twoCodes,
	})
	_, err := Parse(bad)
	wantErr(t, "bad unicharset", err, ErrBadUnicharset)
	// A broken network component is reported as such.
	bad = container(24, map[int][]byte{
		CompLSTM:        (&bb{}).hdr(NTDropout, 0, 0, 1, 1, 0, "d").b,
		CompLSTMUnichar: goodUnichars,
		CompLSTMRecoder: twoCodes,
	})
	_, err = Parse(bad)
	wantErr(t, "bad network", err, ErrUnsupported)
}

func TestParseBigEndianRecoder(t *testing.T) {
	// A big-endian container's recoder is read big-endian: one code, {0}.
	rec := []byte{0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0}
	_, err := ParseRecoder(rec, true)
	wantOK(t, "big-endian", err)
}
