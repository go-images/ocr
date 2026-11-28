// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"fmt"
	"testing"
)

// safe runs f and turns a panic into an error: a guard whose removal makes the
// code crash must still be held by an assertion, not by the crash. (The file
// name sorts first, so these run before the tests that would panic.)
func safe(f func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("PANIC: %v", r)
		}
	}()
	return f()
}

func mustRefuse(t *testing.T, name string, f func() error) {
	t.Helper()
	if err := safe(f); err == nil {
		t.Errorf("%s: accepted", name)
	} else if len(err.Error()) >= 6 && err.Error()[:6] == "PANIC:" {
		t.Errorf("%s: %v", name, err)
	}
}

// badFC is a fully connected layer whose weight matrix has an unknown mode.
func badFC() *bb { return (&bb{}).hdr(NTSoftmax, 0, 0, 1, 2, 0, "fc").u8(7) }

func TestNetworkGuardsHoldWithoutCrashing(t *testing.T) {
	parse := func(b []byte) func() error {
		return func() error { _, err := parseN(b); return err }
	}
	mustRefuse(t, "fc weights", parse(badFC().b))
	mustRefuse(t, "series of no children", parse(plumbingOf(NTSeries, 0, 0, 0).b))
	mustRefuse(t, "series of one child", parse(seriesOf(inputNode(0, 1)).b))
	w := &bb{}
	w.hdr(NTParallel, 0, 0, 1, 1, 0, "p").u32(MaxPlumbingSize + 1)
	mustRefuse(t, "too many children", parse(w.b))
	mustRefuse(t, "bad child", parse(plumbingOf(NTParallel, 0, 1, 1, badFC(), badFC()).b))
	mustRefuse(t, "lstm gate", parse((&bb{}).hdr(NTLSTM, 0, 0, 1, 1, 0, "l").i32(3).u8(7).b))
	mustRefuse(t, "lstm softmax child", parse(lstmNode(NTLSTMSoftmax, 1, 2, 4, 1, 5, 4, badFC()).b))
	for _, ty := range []NetType{-1, ntCount} {
		got := ""
		if err := safe(func() error { got = ty.String(); return nil }); err != nil || got != fmt.Sprintf("NetType(%d)", int(ty)) {
			t.Errorf("NetType(%d).String() = %q, %v", int(ty), got, err)
		}
	}
}

func TestModelGuardsHoldWithoutCrashing(t *testing.T) {
	parse := func(b []byte) func() error {
		return func() error { _, err := Parse(b); return err }
	}
	mustRefuse(t, "container", parse([]byte{1}))
	comps := func(lstm, ucs, rec []byte) []byte {
		return container(24, map[int][]byte{CompLSTM: lstm, CompLSTMUnichar: ucs, CompLSTMRecoder: rec})
	}
	mustRefuse(t, "lstm component", parse(comps([]byte{99}, goodUnichars, recoderBytes())))
	mustRefuse(t, "unicharset", parse(comps(goodLSTMComponent(0, 0), []byte("x"), recoderBytes())))
	mustRefuse(t, "recoder", parse(comps(goodLSTMComponent(0, TFCompressCharset), goodUnichars, []byte{0xff, 0xff, 0xff, 0xff})))
	mustRefuse(t, "net", func() error { _, err := parseLSTMComponent([]byte{99}, false); return err })
}

func TestCharsetGuardsHoldWithoutCrashing(t *testing.T) {
	ucs := func(s string) func() error {
		return func() error { _, err := ParseUnicharset([]byte(s)); return err }
	}
	mustRefuse(t, "fewer lines than count", ucs("3\nNULL 0\n"))
	mustRefuse(t, "last line missing", ucs("2\nNULL 0"))
	mustRefuse(t, "one field", ucs("2\nNULL 0\nb\n"))
	rec := func(b []byte) func() error {
		return func() error { _, err := ParseRecoder(b, false); return err }
	}
	mustRefuse(t, "code length", rec((&bb{}).u32(1).i8(0).u32(MaxCodeLen+1).raw(make([]byte, 4*(MaxCodeLen+1))).b))
	mustRefuse(t, "negative code", rec(recoderBytes([]int32{-1})))
	mustRefuse(t, "code at 0xFFFF", rec(recoderBytes([]int32{0xFFFF})))
	rc, err := ParseRecoder(recoderBytes([]int32{1}, []int32{2}), false)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []int{-1, 2} {
		var ok bool
		if err := safe(func() error { _, ok = rc.Encode(id); return nil }); err != nil || ok {
			t.Errorf("Encode(%d) = %v, %v", id, ok, err)
		}
	}
}
