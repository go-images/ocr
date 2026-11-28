// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"encoding/binary"
	"math"
)

// bb builds little-endian serialised fixtures byte by byte.
type bb struct{ b []byte }

func (w *bb) u8(v uint8) *bb   { w.b = append(w.b, v); return w }
func (w *bb) i8(v int8) *bb    { return w.u8(uint8(v)) }
func (w *bb) u32(v uint32) *bb { w.b = binary.LittleEndian.AppendUint32(w.b, v); return w }
func (w *bb) i32(v int32) *bb  { return w.u32(uint32(v)) }
func (w *bb) f64(v float64) *bb {
	w.b = binary.LittleEndian.AppendUint64(w.b, math.Float64bits(v))
	return w
}
func (w *bb) str(s string) *bb { w.u32(uint32(len(s))); w.b = append(w.b, s...); return w }
func (w *bb) raw(p []byte) *bb { w.b = append(w.b, p...); return w }

// hdr writes a layer header in the order parseNode reads it.
func (w *bb) hdr(typ NetType, training int8, flags, ni, no, nw int32, name string) *bb {
	return w.i8(int8(typ)).i8(training).i8(0).i32(flags).i32(ni).i32(no).i32(nw).str(name)
}

// floatW is a float WeightMatrix of rows x cols zeros (0.5 for the payload).
func (w *bb) floatW(rows, cols uint32) *bb {
	w.u8(128).u32(rows).u32(cols).raw(make([]byte, 8))
	for i := uint32(0); i < rows*cols; i++ {
		w.f64(0.5)
	}
	return w
}

// intW is an int8 WeightMatrix with the given scales.
func (w *bb) intW(rows, cols uint32, scales ...float64) *bb {
	w.u8(129).u32(rows).u32(cols).u8(0)
	for i := uint32(0); i < rows*cols; i++ {
		w.u8(uint8(i))
	}
	w.u32(uint32(len(scales)))
	for _, s := range scales {
		w.f64(s)
	}
	return w
}

func inputNode(ni, no int32) *bb {
	w := &bb{}
	w.hdr(NTInput, 0, 0, ni, no, 0, "in")
	return w.i32(1).i32(2).i32(3).i32(no).i32(5) // depth = no, as a real Input has it
}

func fcNode(typ NetType, ni, no int32) *bb {
	w := &bb{}
	w.hdr(typ, 0, 0, ni, no, 0, "fc")
	return w.floatW(uint32(no), uint32(ni+1))
}

// seriesOf serialises a Series of the given children.
func seriesOf(children ...*bb) *bb {
	w := &bb{}
	w.hdr(NTSeries, 0, 0, 0, 0, 0, "s").u32(uint32(len(children)))
	for _, c := range children {
		w.raw(c.b)
	}
	return w
}

// plumbingOf serialises a plumbing layer of type t with header ni/no.
func plumbingOf(t NetType, flags, ni, no int32, children ...*bb) *bb {
	w := &bb{}
	w.hdr(t, 0, flags, ni, no, 0, "p").u32(uint32(len(children)))
	for _, c := range children {
		w.raw(c.b)
	}
	return w
}

// lstmNode serialises an LSTM layer whose gates are rows x cols float matrices
// (n of them); tail is appended (the softmax child of LSTMSoftmax variants).
func lstmNode(typ NetType, ni, no, na int32, rows, cols uint32, gates int, tail *bb) *bb {
	w := &bb{}
	w.hdr(typ, 0, 0, ni, no, 0, "l").i32(na)
	for i := 0; i < gates; i++ {
		w.floatW(rows, cols)
	}
	if tail != nil {
		w.raw(tail.b)
	}
	return w
}

func parseN(b []byte) (*Node, error) {
	p := &netParser{r: newReader(b, false)}
	n, err := p.parseNode(0)
	return settle(p.r, n, err)
}

// settle is the one place production looks at a short read (see
// parseLSTMComponent): what the file ran out of overrides the checks that ran
// on the zeros after it.
func settle[T any](r *reader, v T, err error) (T, error) {
	if r.err != nil {
		var zero T
		return zero, r.err
	}
	return v, err
}

// container serialises a .traineddata with the given components (n entries).
func container(n int, comps map[int][]byte) []byte {
	hdr := 4 + 8*n
	off := make([]int64, n)
	for i := range off {
		off[i] = -1
	}
	body := []byte{}
	for i := 0; i < n; i++ {
		if c, ok := comps[i]; ok {
			off[i] = int64(hdr + len(body))
			body = append(body, c...)
		}
	}
	b := binary.LittleEndian.AppendUint32(nil, uint32(n))
	for _, o := range off {
		b = binary.LittleEndian.AppendUint64(b, uint64(o))
	}
	return append(b, body...)
}

// goodLSTMComponent is a minimal valid recogniser: Series[Input, Softmax 1->2].
func goodLSTMComponent(nullChar int32, flags int32) []byte {
	net := seriesOf(inputNode(0, 1), fcNode(NTSoftmax, 1, 2))
	w := &bb{b: net.b}
	w.str("[1,0,0,1 O1c2]").i32(flags).i32(0).i32(0).i32(nullChar)
	w.u32(0).u32(0).u32(0) // adam_beta, learning_rate, momentum (float32 bits)
	return w.b
}

func recoderBytes(codes ...[]int32) []byte {
	w := &bb{}
	w.u32(uint32(len(codes)))
	for _, c := range codes {
		w.i8(0).u32(uint32(len(c)))
		for _, v := range c {
			w.i32(v)
		}
	}
	return w.b
}

var goodUnichars = []byte("2\nNULL 0\na 0\n")

func goodFile(flags int32, recoder []byte) []byte {
	return container(24, map[int][]byte{
		CompLSTM:        goodLSTMComponent(0, flags),
		CompLSTMUnichar: goodUnichars,
		CompLSTMRecoder: recoder,
	})
}
