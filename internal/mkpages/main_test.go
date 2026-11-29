// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"bytes"
	"errors"
	"image"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-images/ocr/internal/pagegen"
)

// The committed pages are what the generator writes now.
func TestCommittedPagesAreCurrent(t *testing.T) {
	dir := t.TempDir()
	cmd := RootCmd()
	cmd.SetArgs([]string{dir})
	if err := cmd.Execute(); err != nil {
		t.Fatal(err)
	}
	names, err := filepath.Glob(filepath.Join(dir, "*"))
	if err != nil || len(names) != 10 {
		t.Fatalf("%d files, %v", len(names), err)
	}
	for _, n := range names {
		fresh, _ := os.ReadFile(n)
		old, err := os.ReadFile(filepath.Join("..", "..", "testdata", "pages", filepath.Base(n)))
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Equal(fresh, old) {
			continue
		}
		// The rasteriser rounds differently with and without fused multiply-add,
		// so the same page is not the same bytes on every architecture. Text is
		// exact; a picture may differ by anti-aliasing.
		if filepath.Ext(n) == ".txt" {
			t.Errorf("%s differs from the committed copy: run `go run ./internal/mkpages testdata/pages`", filepath.Base(n))
			continue
		}
		step, frac, err := pngDiff(fresh, old)
		t.Logf("%s: largest grey step %d, %.4f%% of pixels, %v", filepath.Base(n), step, 100*frac, err)
		if err != nil || step > maxGrey || frac > maxBad {
			t.Errorf("%s differs from the committed copy (largest step %d, %.3f%% of pixels, %v): run `go run ./internal/mkpages testdata/pages`",
				filepath.Base(n), step, 100*frac, err)
		}
	}
}

// The allowed anti-aliasing difference between architectures: a grey step of at
// most maxGrey, on at most maxBad of the pixels.
const (
	maxGrey = 4     // measured on amd64 against arm64: 1
	maxBad  = 0.001 // measured: at most 0.031 %
)

// pngDiff is the largest grey difference between two PNGs, and the fraction of
// pixels that differ at all.
func pngDiff(a, b []byte) (step int, frac float64, err error) {
	ia, err := png.Decode(bytes.NewReader(a))
	if err != nil {
		return 0, 0, err
	}
	ib, err := png.Decode(bytes.NewReader(b))
	if err != nil {
		return 0, 0, err
	}
	if ia.Bounds() != ib.Bounds() {
		return 0, 0, errors.New("sizes differ")
	}
	r := ia.Bounds()
	n := 0
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			pa, _, _, _ := ia.At(x, y).RGBA()
			pb, _, _, _ := ib.At(x, y).RGBA()
			d := int(pa>>8) - int(pb>>8)
			if d < 0 {
				d = -d
			}
			if d != 0 {
				n++
			}
			step = max(step, d)
		}
	}
	return step, float64(n) / float64(r.Dx()*r.Dy()), nil
}

func wantErr(t *testing.T, name string, err error, want string) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("%s: got %v, want an error with %q", name, err, want)
	}
}

func TestRefusals(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	wantErr(t, "a directory under a file", run(filepath.Join(file, "sub")), "directory:")
	// A png and a txt where a directory is: each write fails on its own.
	blockedPNG := filepath.Join(dir, "blockedpng")
	if err := os.MkdirAll(filepath.Join(blockedPNG, "prose1.png"), 0o755); err != nil {
		t.Fatal(err)
	}
	wantErr(t, "image", run(blockedPNG), "image:")
	blockedTXT := filepath.Join(dir, "blockedtxt")
	if err := os.MkdirAll(filepath.Join(blockedTXT, "prose1.txt"), 0o755); err != nil {
		t.Fatal(err)
	}
	wantErr(t, "text", run(blockedTXT), "text:")

	boom := errors.New("boom")
	defer func(p func() ([]pagegen.Doc, error), e func(io.Writer, image.Image) error) { pages, encodePNG = p, e }(pages, encodePNG)
	pages = func() ([]pagegen.Doc, error) { return nil, boom }
	wantErr(t, "pages", run(dir), "pages: boom")
	pages = pagegen.Set
	encodePNG = func(io.Writer, image.Image) error { return boom }
	wantErr(t, "encode", run(dir), "encode: boom")
	pages, encodePNG = pagegen.Set, png.Encode

	cmd := RootCmd()
	cmd.SetArgs(nil)
	cmd.SetErr(&bytes.Buffer{})
	if err := cmd.Execute(); err == nil {
		t.Error("no argument accepted")
	}
}

func TestMainExit(t *testing.T) {
	saved, savedExit := os.Args, osExit
	defer func() { os.Args, osExit = saved, savedExit }()
	code := 0
	osExit = func(c int) { code = c }
	os.Args = []string{"mkpages"}
	main()
	if code != 1 {
		t.Errorf("exit %d", code)
	}
}
