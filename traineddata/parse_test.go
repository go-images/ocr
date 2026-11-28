// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package traineddata

import (
	"errors"
	"os"
	"testing"

	"github.com/go-images/ocr/internal/modelcache"
)

func loadEng(t *testing.T) []byte {
	t.Helper()
	p, err := modelcache.Path()
	if err != nil {
		t.Skipf("model unavailable offline: %v", err)
	}
	b, err := os.ReadFile(p)
	if err != nil {
		t.Skip(err)
	}
	return b
}

func TestParseEng(t *testing.T) {
	m, err := Parse(loadEng(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("spec=%q flags=%d null=%d outputs=%d unichars=%d code range=%d",
		m.NetworkSpec, m.TrainingFlags, m.NullChar, m.Net.No, m.Unicharset.Size(), m.Recoder.CodeRange)
	if m.Net.Type != NTSeries {
		t.Fatalf("top layer %v", m.Net.Type)
	}
	if m.Unicharset.Unichar[0] != " " {
		t.Fatalf("id 0 = %q", m.Unicharset.Unichar[0])
	}
}

func TestContainerRefusals(t *testing.T) {
	cases := map[string][]byte{
		"empty":      {},
		"short":      {1, 0},
		"zero":       {0, 0, 0, 0},
		"huge":       {0xff, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 0x7f},
		"table":      {5, 0, 0, 0, 1, 2, 3},
		"offsetpast": append([]byte{1, 0, 0, 0}, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f),
	}
	for name, b := range cases {
		if _, err := ParseContainer(b); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	// A valid container with an out-of-range offset names ErrBadOffset.
	b := append([]byte{1, 0, 0, 0}, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f)
	if _, err := ParseContainer(b); !errors.Is(err, ErrBadOffset) {
		t.Errorf("got %v, want ErrBadOffset", err)
	}
}

func TestUnicharsetRefusals(t *testing.T) {
	for name, s := range map[string]string{
		"nocount":  "x\n",
		"zero":     "0\n",
		"toobig":   "99999999\n",
		"short":    "3\nNULL 0\n",
		"dup":      "2\nNULL 0\nNULL 0\n",
		"badprops": "1\na zz\n",
	} {
		if _, err := ParseUnicharset([]byte(s)); !errors.Is(err, ErrBadUnicharset) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestRecoderRefusals(t *testing.T) {
	if _, err := ParseRecoder([]byte{0xff, 0xff, 0xff, 0xff}, false); err == nil {
		t.Error("huge count accepted")
	}
	// one code of length 10
	b := []byte{1, 0, 0, 0, 0, 10, 0, 0, 0}
	if _, err := ParseRecoder(b, false); !errors.Is(err, ErrBadRecoder) {
		t.Errorf("long code: %v", err)
	}
}
