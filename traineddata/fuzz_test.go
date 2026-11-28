// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

type wbuf struct{ bytes.Buffer }

func (b *wbuf) u8(v uint8)   { b.WriteByte(v) }
func (b *wbuf) u32(v uint32) { binary.Write(b, binary.LittleEndian, v) }
func (b *wbuf) i32(v int32)  { binary.Write(b, binary.LittleEndian, v) }
func (b *wbuf) f32(v float32) {
	binary.Write(b, binary.LittleEndian, v)
}
func (b *wbuf) f64(v float64) { binary.Write(b, binary.LittleEndian, math.Float64bits(v)) }
func (b *wbuf) str(s string)  { b.u32(uint32(len(s))); b.WriteString(s) }

// header writes a layer header with the type by name.
func (b *wbuf) header(typ string, ni, no int32, name string) {
	b.u8(0)
	b.str(typ)
	b.u8(0) // training disabled
	b.u8(0) // needs_to_backprop
	b.i32(0)
	b.i32(ni)
	b.i32(no)
	b.i32(0)
	b.str(name)
}

// floatWeights writes a float (double) WeightMatrix.
func (b *wbuf) floatWeights(rows, cols int, v float64) {
	b.u8(128)
	b.u32(uint32(rows))
	b.u32(uint32(cols))
	b.f64(0)
	for i := 0; i < rows*cols; i++ {
		b.f64(v)
	}
}

// int8Weights writes an int8 WeightMatrix.
func (b *wbuf) int8Weights(rows, cols int) {
	b.u8(128 | 1)
	b.u32(uint32(rows))
	b.u32(uint32(cols))
	b.u8(0)
	for i := 0; i < rows*cols; i++ {
		b.u8(uint8(i%7) + 1)
	}
	b.u32(uint32(rows))
	for i := 0; i < rows; i++ {
		b.f64(0.5)
	}
}

// tinyTraineddata builds a valid little-endian file: Series{Input, Softmax}.
func tinyTraineddata(intMode bool) []byte {
	var net wbuf
	net.header("Series", 1, 3, "tiny")
	net.u32(2)
	net.header("Input", 1, 1, "in")
	for _, v := range []int32{1, 36, 0, 1, 0} {
		net.i32(v)
	}
	net.header("Softmax", 1, 3, "out")
	if intMode {
		net.int8Weights(3, 2)
	} else {
		net.floatWeights(3, 2, 0.25)
	}
	net.str("[1,36,0,1O1c3]")
	flags := int32(0)
	if intMode {
		flags = TFIntMode
	}
	net.i32(flags)
	net.i32(0) // training_iteration
	net.i32(0) // sample_iteration
	net.i32(2) // null char
	net.f32(0) // adam_beta
	net.f32(0) // learning_rate
	net.f32(0) // momentum
	ucs := []byte("3\nNULL 0\na 3\nb 3\n")
	rec := []byte{0, 0, 0, 0}

	var out wbuf
	const slots = NumComponents
	out.u32(slots)
	pos := int64(4 + 8*slots)
	offs := make([]int64, slots)
	for i := range offs {
		offs[i] = -1
	}
	comps := map[int][]byte{CompLSTM: net.Bytes(), CompLSTMUnichar: ucs, CompLSTMRecoder: rec}
	for _, i := range []int{CompLSTM, CompLSTMUnichar, CompLSTMRecoder} {
		offs[i] = pos
		pos += int64(len(comps[i]))
	}
	for _, o := range offs {
		binary.Write(&out, binary.LittleEndian, o)
	}
	for _, i := range []int{CompLSTM, CompLSTMUnichar, CompLSTMRecoder} {
		out.Write(comps[i])
	}
	return out.Bytes()
}

func TestParseTiny(t *testing.T) {
	for _, intMode := range []bool{false, true} {
		m, err := Parse(tinyTraineddata(intMode))
		if err != nil {
			t.Fatalf("int=%v: %v", intMode, err)
		}
		if m.Net.No != 3 || m.NullChar != 2 || m.Unicharset.Size() != 3 {
			t.Fatalf("int=%v: %+v", intMode, m)
		}
		w := m.Net.Children[1].W
		if w.Int != intMode || w.Rows != 3 || w.Cols != 2 {
			t.Fatalf("int=%v: weights %+v", intMode, w)
		}
	}
}

// TestWriteCorpus regenerates testdata/fuzz/FuzzParse (the committed corpus):
// the valid tiny files, truncations of them and single-field corruptions.
// Run it with GO_OCR_WRITE_CORPUS=1.
func TestWriteCorpus(t *testing.T) {
	if os.Getenv("GO_OCR_WRITE_CORPUS") != "1" {
		t.Skip("set GO_OCR_WRITE_CORPUS=1 to rewrite the corpus")
	}
	dir := filepath.Join("testdata", "fuzz", "FuzzParse")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(name string, b []byte) {
		body := "go test fuzz v1\n[]byte(" + strconv.Quote(string(b)) + ")\n"
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, intMode := range []bool{false, true} {
		b := tinyTraineddata(intMode)
		tag := map[bool]string{false: "float", true: "int8"}[intMode]
		write("tiny-"+tag, b)
		write("tiny-"+tag+"-half", b[:len(b)/2])
		write("tiny-"+tag+"-short", b[:len(b)-1])
		for _, at := range []int{4, 12, 4 + 8*NumComponents, 4 + 8*NumComponents + 5, 4 + 8*NumComponents + 40} {
			if at < len(b) {
				c := append([]byte(nil), b...)
				c[at] ^= 0xff
				write(fmt.Sprintf("tiny-%s-flip%d", tag, at), c)
			}
		}
	}
}

// FuzzParse feeds arbitrary bytes to the whole parser: it must return an error
// or a model, never panic, hang or allocate beyond its bounds.
func FuzzParse(f *testing.F) {
	for _, intMode := range []bool{false, true} {
		b := tinyTraineddata(intMode)
		f.Add(b)
		f.Add(b[:len(b)/2])
		f.Add(b[:len(b)-1])
	}
	f.Add([]byte{})
	f.Add([]byte{1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			t.Skip()
		}
		m, err := Parse(data)
		if err == nil && (m == nil || m.Net == nil) {
			t.Fatal("nil model without error")
		}
	})
}
