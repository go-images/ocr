// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/go-images/ocr"
)

// Security review round 1, finding 5: the text mode must not print what a model
// (or a caller-built page) puts in a word to a terminal.
func TestTextPrintsNoTerminalEscapes(t *testing.T) {
	p := &ocr.Page{Words: []ocr.Word{
		{Text: "a\x1b[2Jb\x00\x07", Block: 0, Line: 0},
		{Text: "\x9b31m\xffc‮d", Block: 0, Line: 1},
	}}
	got := text(p)
	if want := "a[2Jb\n31mcd\n"; got != want {
		t.Errorf("text %q, want %q", got, want)
	}
	if !utf8.ValidString(got) || strings.ContainsAny(got, "\x00\x07\x1b\x9b") {
		t.Errorf("escapes left in %q", got)
	}
}
