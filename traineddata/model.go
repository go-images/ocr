// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of LSTMRecognizer::DeSerialize and LoadCharsets
// (src/lstm/lstmrecognizer.cpp:156-246), (C) Google Inc., Apache-2.0.

package traineddata

import "fmt"

// MaxFileSize is the largest .traineddata accepted by Load (the biggest
// tessdata_best language is about 30 MB).
const MaxFileSize = 1 << 30

// Training flags (lstmrecognizer.h:45).
const (
	TFIntMode         = 1
	TFCompressCharset = 64
)

// Model is a recogniser read from the LSTM components of a .traineddata file.
type Model struct {
	Net        *Node
	Unicharset *Unicharset
	Recoder    *Recoder
	// NetworkSpec is the VGSL string the network was built from.
	NetworkSpec string
	// TrainingFlags is lstmrecognizer.h's training_flags_.
	TrainingFlags int32
	// SampleIteration seeds the random generator (SetRandomSeed).
	SampleIteration int32
	// NullChar is the CTC blank label.
	NullChar int
}

// IsRecoding reports whether labels are recoded unichar ids.
func (m *Model) IsRecoding() bool { return m.TrainingFlags&TFCompressCharset != 0 }

// Parse reads a complete .traineddata file. The LSTM, LSTM unicharset and
// LSTM recoder components must be present (models with embedded charsets are
// refused with ErrMissing).
func Parse(data []byte) (*Model, error) {
	if len(data) > MaxFileSize {
		return nil, fmt.Errorf("%w: file of %d bytes", ErrTooLarge, len(data))
	}
	f, err := ParseContainer(data)
	if err != nil {
		return nil, err
	}
	lstmB, ok := f.Component(CompLSTM)
	if !ok {
		return nil, fmt.Errorf("%w: LSTM component", ErrMissing)
	}
	ucsB, ok1 := f.Component(CompLSTMUnichar)
	recB, ok2 := f.Component(CompLSTMRecoder)
	if !ok1 || !ok2 {
		return nil, fmt.Errorf("%w: LSTM unicharset/recoder components", ErrMissing)
	}
	m, err := parseLSTMComponent(lstmB, f.BigEndian)
	if err != nil {
		return nil, err
	}
	if m.Unicharset, err = ParseUnicharset(ucsB); err != nil {
		return nil, err
	}
	if m.IsRecoding() {
		if m.Recoder, err = ParseRecoderMax(recB, f.BigEndian, m.Unicharset.Size()); err != nil {
			return nil, err
		}
		// Every unichar has exactly one code, and the decoder indexes the
		// unicharset with what the recoder returns.
		if len(m.Recoder.Encoder) != m.Unicharset.Size() {
			return nil, fmt.Errorf("%w: %d codes for %d characters", ErrBadRecoder, len(m.Recoder.Encoder), m.Unicharset.Size())
		}
		c, ok := m.Recoder.Encode(UnicharSpace)
		if !ok || c.Len == 0 || c.V[0] != UnicharSpace {
			return nil, fmt.Errorf("%w: space was garbled in recoding", ErrBadRecoder)
		}
	} else {
		m.Recoder = passThrough(m.Unicharset.Size())
		m.TrainingFlags |= TFCompressCharset
	}
	if m.Recoder.CodeRange > m.Net.No {
		return nil, fmt.Errorf("%w: recoder code range %d exceeds %d network outputs", ErrBadRecoder, m.Recoder.CodeRange, m.Net.No)
	}
	return m, nil
}

// PassThroughRecoder returns the identity recoder for n labels, used by models
// that do not compress their charset.
func PassThroughRecoder(n int) *Recoder { return passThrough(n) }

func passThrough(n int) *Recoder {
	rc := &Recoder{Encoder: make([]Code, n), CodeRange: n}
	rc.decoder = make(map[codeKey]int, n)
	rc.validFrst = make([]bool, n)
	for i := range rc.Encoder {
		rc.Encoder[i] = Code{Len: 1}
		rc.Encoder[i].V[0] = int32(i)
		rc.decoder[codeKey{1, rc.Encoder[i].V}] = i
		rc.validFrst[i] = true
	}
	return rc
}

func parseLSTMComponent(b []byte, bigEndian bool) (*Model, error) {
	r := newReader(b, bigEndian)
	m, err := readLSTMComponent(r)
	// The one place a short read is looked at: it sticks in the reader, every
	// read after it is a zero, and the checks in between may say anything about
	// those zeros. What the file ran out of is the answer.
	if r.err != nil {
		return nil, r.err
	}
	return m, err
}

func readLSTMComponent(r *reader) (*Model, error) {
	net, err := (&netParser{r: r}).parseNode(0)
	if err != nil {
		return nil, err
	}
	m := &Model{Net: net}
	m.NetworkSpec, _ = r.str()
	m.TrainingFlags, _ = r.i32()
	_, _ = r.i32() // training_iteration
	m.SampleIteration, _ = r.i32()
	nc, _ := r.i32()
	if nc < 0 || int(nc) >= net.No {
		return nil, fmt.Errorf("%w: null char %d out of range for %d outputs", ErrBadNetwork, nc, net.No)
	}
	m.NullChar = int(nc)
	for i := 0; i < 3; i++ { // adam_beta, learning_rate, momentum
		_, _ = r.f32()
	}
	if net.Type != NTSeries && net.Type != NTParallel {
		// Recognisers are always a Series; a bare layer cannot be a model.
		if !net.Type.IsPlumbing() {
			return nil, fmt.Errorf("%w: top-level layer %v", ErrBadNetwork, net.Type)
		}
	}
	return m, nil
}
