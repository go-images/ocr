// Copyright 2026 The go-ocr authors. BSD-3-Clause.

//go:build corpus

package lstm

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

// TestWriteFuzzCorpus writes testdata/fuzz/FuzzRecognize: the models of the
// security review (traineddata/testdata/review, raw files) and the FuzzParse
// corpus (already in the corpus format). It is a generator, not a test of the
// package: `go test -tags corpus -run TestWriteFuzzCorpus ./lstm`.
func TestWriteFuzzCorpus(t *testing.T) {
	dst := filepath.Join("testdata", "fuzz", "FuzzRecognize")
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	raw, err := filepath.Glob(filepath.Join("..", "traineddata", "testdata", "review", "*.traineddata"))
	if err != nil || len(raw) == 0 {
		t.Fatalf("review models: %v %v", raw, err)
	}
	for _, p := range raw {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		name := "review-" + filepath.Base(p[:len(p)-len(".traineddata")])
		body := "go test fuzz v1\n[]byte(" + strconv.Quote(string(b)) + ")\n"
		if err := os.WriteFile(filepath.Join(dst, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	seeds, err := filepath.Glob(filepath.Join("..", "traineddata", "testdata", "fuzz", "FuzzParse", "*"))
	if err != nil || len(seeds) == 0 {
		t.Fatalf("FuzzParse corpus: %v %v", seeds, err)
	}
	for _, p := range seeds {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dst, "parse-"+filepath.Base(p)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
