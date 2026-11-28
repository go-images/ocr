// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Ports of UNICHARSET::load_via_fgets (src/ccutil/unicharset.cpp:786) and
// UnicharCompress::DeSerialize (src/ccutil/unicharcompress.cpp:323,
// unicharcompress.h:80), (C) Google Inc., Apache-2.0. Only the fields needed to
// turn network labels into text are kept (the glyph metrics are parsed away).

package traineddata

import (
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

// MaxNumClasses is tesseract's MAX_NUM_CLASSES, the unicharset size cap.
const MaxNumClasses = 8192

// Special unichar ids (unichar.h).
const (
	UnicharSpace   = 0
	UnicharJoined  = 1
	UnicharBroken  = 2
	InvalidUnichar = -1
)

// Unicharset maps unichar ids to their UTF-8 text.
type Unicharset struct {
	// Unichar is the text of each id; "NULL" in the file reads as " ".
	Unichar []string
	// Normed is the normalised text used for output (get_normed_unichar).
	Normed []string
}

// Size is the number of ids.
func (u *Unicharset) Size() int { return len(u.Unichar) }

// ParseUnicharset reads the text unicharset format: a count line, then one
// line per id: "<unichar> <hex properties> [metrics] [script ...] [normed]".
func ParseUnicharset(b []byte) (*Unicharset, error) {
	lines := strings.Split(string(b), "\n") // never empty: Split returns at least one element
	n, err := strconv.Atoi(strings.TrimSpace(lines[0]))
	if err != nil || n <= 0 {
		return nil, fmt.Errorf("%w: bad count line %q", ErrBadUnicharset, truncate(lines[0], 40))
	}
	if n > MaxNumClasses {
		return nil, fmt.Errorf("%w: %d characters, more than %d", ErrBadUnicharset, n, MaxNumClasses)
	}
	if len(lines)-1 < n {
		return nil, fmt.Errorf("%w: %d lines for %d characters", ErrBadUnicharset, len(lines)-1, n)
	}
	u := &Unicharset{Unichar: make([]string, 0, n), Normed: make([]string, 0, n)}
	seen := make(map[string]struct{}, n)
	for id := 0; id < n; id++ {
		fields := strings.Fields(lines[1+id])
		if len(fields) < 2 {
			return nil, fmt.Errorf("%w: line for id %d has %d fields", ErrBadUnicharset, id, len(fields))
		}
		ch := fields[0]
		if ch == "NULL" {
			ch = " "
		}
		if !utf8.ValidString(ch) {
			return nil, fmt.Errorf("%w: id %d is not valid UTF-8", ErrBadUnicharset, id)
		}
		if _, dup := seen[ch]; dup {
			return nil, fmt.Errorf("%w: id %d duplicates an earlier character", ErrBadUnicharset, id)
		}
		seen[ch] = struct{}{}
		if _, err := strconv.ParseUint(fields[1], 16, 32); err != nil {
			return nil, fmt.Errorf("%w: id %d properties %q", ErrBadUnicharset, id, truncate(fields[1], 20))
		}
		// Full lines are "<ch> <props> <metrics> <script> <other_case> <direction>
		// <mirror> <normed>"; shorter forms fall back to the character itself.
		normed := ch
		if len(fields) >= 8 && fields[7] != "" {
			normed = fields[7]
		}
		u.Unichar = append(u.Unichar, ch)
		u.Normed = append(u.Normed, normed)
	}
	return u, nil
}

func truncate(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

// Code is one recoded label sequence (RecodedCharID).
type Code struct {
	SelfNormalized int8
	Len            int
	V              [MaxCodeLen]int32
}

// Recoder is the UnicharCompress encoder with the derived decoding tables.
type Recoder struct {
	Encoder   []Code
	CodeRange int
	decoder   map[codeKey]int
	validFrst []bool
}

type codeKey struct {
	n int
	v [MaxCodeLen]int32
}

// ParseRecoder reads the serialised encoder (a vector of RecodedCharID).
func ParseRecoder(b []byte, bigEndian bool) (*Recoder, error) {
	return ParseRecoderMax(b, bigEndian, MaxNumClasses)
}

// ParseRecoderMax is ParseRecoder refusing (ErrBadRecoder) more than max codes
// before allocating them: there is one code per unichar, so a caller that has
// the unicharset passes its size.
func ParseRecoderMax(b []byte, bigEndian bool, max int) (*Recoder, error) {
	r := newReader(b, bigEndian)
	// A short read (or a count that cannot fit) is a zero and sticks in the
	// reader: the loop below then runs on zeros, and the one check after it
	// reports what the file ran out of.
	n, _ := r.vecCount(5) // each element holds at least int8 + uint32 (an empty code)
	if n > max {
		return nil, fmt.Errorf("%w: %d codes for at most %d characters", ErrBadRecoder, n, max)
	}
	rc := &Recoder{Encoder: make([]Code, n)}
	maxCode := int32(-1)
	for i := range rc.Encoder {
		c := &rc.Encoder[i]
		c.SelfNormalized, _ = r.i8()
		l, _ := r.u32()
		if l > MaxCodeLen {
			return nil, fmt.Errorf("%w: code length %d", ErrBadRecoder, l)
		}
		c.Len = int(l)
		for k := 0; k < c.Len; k++ {
			v, _ := r.i32()
			if v < 0 || v >= 0xFFFF {
				return nil, fmt.Errorf("%w: code value %d", ErrBadRecoder, v)
			}
			c.V[k] = v
			if v > maxCode {
				maxCode = v
			}
		}
	}
	if r.err != nil {
		return nil, fmt.Errorf("%w: %v", ErrBadRecoder, r.err)
	}
	rc.CodeRange = int(maxCode) + 1
	rc.decoder = make(map[codeKey]int, n)
	rc.validFrst = make([]bool, rc.CodeRange)
	for id := range rc.Encoder {
		c := rc.Encoder[id]
		rc.decoder[codeKey{c.Len, c.V}] = id
		if c.Len > 0 {
			rc.validFrst[c.V[0]] = true
		}
	}
	return rc, nil
}

// Decode returns the unichar id of the code v[:n], or InvalidUnichar.
func (rc *Recoder) Decode(v []int32) int {
	if len(v) == 0 || len(v) > MaxCodeLen {
		return InvalidUnichar
	}
	k := codeKey{n: len(v)}
	copy(k.v[:], v)
	if id, ok := rc.decoder[k]; ok {
		return id
	}
	return InvalidUnichar
}

// IsValidFirstCode reports whether label can start a code.
func (rc *Recoder) IsValidFirstCode(label int32) bool {
	return label >= 0 && int(label) < len(rc.validFrst) && rc.validFrst[label]
}

// Encode returns the code of a unichar id.
func (rc *Recoder) Encode(id int) (Code, bool) {
	if id < 0 || id >= len(rc.Encoder) {
		return Code{}, false
	}
	return rc.Encoder[id], true
}
