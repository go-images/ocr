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
		if !bytes.Equal(fresh, old) {
			t.Errorf("%s differs from the committed copy: run `go run ./internal/mkpages testdata/pages`", filepath.Base(n))
		}
	}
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
