// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package lstm

import (
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-images/ocr/internal/modelcache"
	"github.com/go-images/ocr/traineddata"
)

func loadRecognizer(t *testing.T) *Recognizer {
	t.Helper()
	p, err := modelcache.Path()
	if err != nil {
		t.Skipf("model unavailable offline: %v", err)
	}
	b, err := os.ReadFile(p)
	if err != nil {
		t.Skip(err)
	}
	m, err := traineddata.Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	r, err := New(m)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func levenshtein(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur := make([]int, len(rb)+1)
		cur[0] = i
		for j := 1; j <= len(rb); j++ {
			c := 1
			if ra[i-1] == rb[j-1] {
				c = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+c)
		}
		prev = cur
	}
	return prev[len(rb)]
}

// The stated bounds of the end-to-end oracle (measured 2026-11-28 on the ten
// recorded lines: 1 character over 323, the "@" the greedy pass keeps in
// "00@17" where Tesseract's beam search drops it).
const (
	maxLineDistance  = 1  // characters, per line
	maxTotalDistance = 2  // characters, over all lines
	minExactLines    = 9  // lines read identically
	wantLines        = 10 // recorded lines
)

// TestOracleLines compares the greedy reading of 36-pixel lines with what
// `tesseract line.png stdout --psm 7 -l eng` (5.5.4, tessdata_fast 4.1.0)
// printed, recorded by internal/mkline.
func TestOracleLines(t *testing.T) {
	r := loadRecognizer(t)
	files, err := filepath.Glob("testdata/lines/line*.png")
	if err != nil || len(files) != wantLines {
		t.Fatalf("%d oracle lines, want %d (%v)", len(files), wantLines, err)
	}
	var total, wrong, exact int
	for _, f := range files {
		fh, err := os.Open(f)
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(fh)
		fh.Close()
		if err != nil {
			t.Fatal(err)
		}
		want, err := os.ReadFile(strings.TrimSuffix(f, ".png") + ".txt")
		if err != nil {
			t.Fatal(err)
		}
		got, err := r.Recognize(img)
		if err != nil {
			t.Fatal(err)
		}
		w := strings.TrimSpace(string(want))
		d := levenshtein(got, w)
		total += len([]rune(w))
		wrong += d
		if d == 0 {
			exact++
		} else {
			t.Logf("%s: distance %d: got %q, tesseract %q", filepath.Base(f), d, got, w)
		}
		if d > maxLineDistance {
			t.Errorf("%s: edit distance %d > %d", f, d, maxLineDistance)
		}
	}
	t.Logf("%d of %d lines identical; total edit distance %d over %d characters", exact, len(files), wrong, total)
	if wrong > maxTotalDistance || exact < minExactLines {
		t.Errorf("%d exact lines (want >= %d), total distance %d (want <= %d)", exact, minExactLines, wrong, maxTotalDistance)
	}
}
