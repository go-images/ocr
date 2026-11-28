// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of TessdataManager::LoadMemBuffer (src/ccutil/tessdatamanager.cpp:110),
// (C) Google Inc., Apache-2.0.

package traineddata

import (
	"encoding/binary"
	"fmt"
)

// Component indices of a .traineddata file (tessdatamanager.h:58).
const (
	CompLangConfig    = 0
	CompUnicharset    = 1
	CompLSTM          = 17
	CompLSTMPuncDawg  = 18
	CompLSTMSysDawg   = 19
	CompLSTMNumDawg   = 20
	CompLSTMUnichar   = 21
	CompLSTMRecoder   = 22
	CompVersion       = 23
	NumComponents     = 24
	maxContainerSlots = 1000 // kMaxNumTessdataEntries
)

// File is a parsed .traineddata container. Components alias the input slice.
type File struct {
	// BigEndian is true when the container was written on a big-endian machine.
	BigEndian bool
	comps     [NumComponents][]byte
	present   [NumComponents]bool
}

// Component returns the bytes of component i and whether it is present.
func (f *File) Component(i int) ([]byte, bool) {
	if i < 0 || i >= NumComponents || !f.present[i] {
		return nil, false
	}
	return f.comps[i], true
}

// ParseContainer splits a .traineddata file into its components. Every
// offset is checked to lie inside data and the offsets of the present
// components must be non-decreasing.
func ParseContainer(data []byte) (*File, error) {
	if len(data) < 4 {
		return nil, fmt.Errorf("%w: %d bytes", ErrBadContainer, len(data))
	}
	n := binary.LittleEndian.Uint32(data)
	f := &File{}
	bo := binary.ByteOrder(binary.LittleEndian)
	if n > maxContainerSlots {
		n = binary.BigEndian.Uint32(data)
		f.BigEndian = true
		bo = binary.BigEndian
		if n > maxContainerSlots {
			return nil, fmt.Errorf("%w: entry count %d", ErrBadContainer, n)
		}
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: no entries", ErrBadContainer)
	}
	if int64(4)+int64(n)*8 > int64(len(data)) {
		return nil, fmt.Errorf("%w: offset table of %d entries", ErrTruncated, n)
	}
	size := int64(len(data))
	off := make([]int64, n)
	for i := range off {
		off[i] = int64(bo.Uint64(data[4+8*i:]))
	}
	for i := 0; i < int(n) && i < NumComponents; i++ {
		if off[i] < 0 {
			continue
		}
		end := size
		for j := i + 1; j < int(n); j++ {
			if off[j] >= 0 {
				end = off[j]
				break
			}
		}
		// An offset past the end of the file is caught here too: either the
		// component ends (at the file size) before it starts, or the next
		// offset, at least as large, is itself past the end.
		if end < off[i] || end > size {
			return nil, fmt.Errorf("%w: component %d spans %d..%d in a file of %d bytes", ErrBadOffset, i, off[i], end, size)
		}
		f.comps[i] = data[off[i]:end]
		f.present[i] = true
	}
	return f, nil
}
