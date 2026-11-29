// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/go-images/ocr/internal/modelcache"
	"github.com/go-images/ocr/lstm"
	"github.com/go-images/ocr/traineddata"
)

func run(args ...string) (string, error) {
	var out, errb bytes.Buffer
	cmd := RootCmd()
	cmd.SetArgs(args)
	cmd.SetOut(&out)
	cmd.SetErr(&errb)
	err := cmd.Execute()
	return out.String(), err
}

func TestUsageErrors(t *testing.T) {
	if _, err := run(); err == nil {
		t.Error("no argument accepted")
	}
	if _, err := run("a", "b"); err == nil {
		t.Error("two arguments accepted")
	}
	if _, err := run("--model", "/nonexistent.traineddata", "x.png"); err == nil {
		t.Error("missing model accepted")
	}
	bad := t.TempDir() + "/bad.traineddata"
	if err := os.WriteFile(bad, []byte("not a model"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := run("--model", bad, "x.png"); err == nil {
		t.Error("garbage model accepted")
	}
}

// pngHeader is a PNG signature and IHDR chunk of the given size and nothing
// else: image.DecodeConfig reads it, image.Decode does not get further.
func pngHeader(w, h uint32) []byte {
	var b bytes.Buffer
	b.WriteString("\x89PNG\r\n\x1a\n")
	var ihdr bytes.Buffer
	binary.Write(&ihdr, binary.BigEndian, struct {
		W, H                         uint32
		Depth, Color, Comp, Filt, Il uint8
	}{w, h, 8, 0, 0, 0, 0})
	binary.Write(&b, binary.BigEndian, uint32(ihdr.Len()))
	body := append([]byte("IHDR"), ihdr.Bytes()...)
	b.Write(body)
	binary.Write(&b, binary.BigEndian, crc32.ChecksumIEEE(body))
	return b.Bytes()
}

func TestReadLimited(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "f")
	for _, c := range []struct {
		n    int
		want bool
	}{{0, true}, {9, true}, {10, true}, {11, false}} {
		if err := os.WriteFile(p, bytes.Repeat([]byte("x"), c.n), 0o644); err != nil {
			t.Fatal(err)
		}
		b, err := readLimited(p, 10)
		if (err == nil) != c.want || (err == nil && len(b) != c.n) {
			t.Errorf("%d bytes under a limit of 10: %d bytes, %v", c.n, len(b), err)
		}
		if err != nil && !strings.Contains(err.Error(), "too large") {
			t.Errorf("the refusal does not say so: %v", err)
		}
	}
	if _, err := readLimited(filepath.Join(dir, "missing"), 10); !errors.Is(err, os.ErrNotExist) {
		t.Error("a missing file was read")
	}
	if _, err := readLimited(dir, 10); err == nil {
		t.Error("a directory was read")
	}
}

func TestImageRefusals(t *testing.T) {
	if _, err := modelcache.Path(); err != nil {
		t.Skipf("model unavailable offline: %v", err)
	}
	dir := t.TempDir()
	put := func(name string, b []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	// More pixels than the limit: refused from the header, by name.
	_, err := run(put("big.png", pngHeader(1<<14, 1<<14)))
	// On a 32-bit build image/png itself refuses the header first, for a size
	// that overflows an int ("dimension overflow"): still a refusal, by name.
	if err == nil || !(strings.Contains(err.Error(), "exceed") ||
		(strconv.IntSize == 32 && strings.Contains(err.Error(), "dimension overflow"))) {
		t.Errorf("a 2^28-pixel image: %v", err)
	}
	// Exactly the limit passes the header check and fails later, on the data.
	_, err = run(put("edge.png", pngHeader(1<<14, 1<<13)))
	if err == nil || strings.Contains(err.Error(), "exceed") {
		t.Errorf("a 2^27-pixel image: %v", err)
	}
	// Not an image at all.
	_, err = run(put("junk.png", []byte("junk")))
	if err == nil || !strings.Contains(err.Error(), "junk.png") {
		t.Errorf("junk: %v", err)
	}
	// A header with no data: DecodeConfig passes, Decode fails, by name.
	_, err = run(put("trunc.png", pngHeader(8, 8)))
	if err == nil || !strings.Contains(err.Error(), "trunc.png") {
		t.Errorf("truncated: %v", err)
	}
	if _, err = run(filepath.Join(dir, "missing.png")); err == nil {
		t.Error("a missing image was read")
	}
}

func TestEachStepFailsOnItsOwn(t *testing.T) {
	oldC, oldP, oldN := cachedModel, parseModel, newRecognizer
	t.Cleanup(func() { cachedModel, parseModel, newRecognizer = oldC, oldP, oldN })
	errC, errP, errN := errors.New("cache"), errors.New("parse"), errors.New("new")
	dir := t.TempDir()
	model := filepath.Join(dir, "m.traineddata")
	if err := os.WriteFile(model, []byte("m"), 0o644); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(dir, "missing")
	cachedModel = func() (string, error) { return "", errC }
	parseModel = func([]byte) (*traineddata.Model, error) { return nil, errP }
	newRecognizer = func(*traineddata.Model) (*lstm.Recognizer, error) { return nil, errN }

	// No --model: the cache is asked, and its refusal is the answer.
	if _, err := recognise("", missing); !errors.Is(err, errC) {
		t.Errorf("cache: %v", err)
	}
	// The cache's path is the model that is read, and the parser refuses it.
	cachedModel = func() (string, error) { return model, nil }
	_, err := recognise("", missing)
	if !errors.Is(err, errP) || !strings.Contains(err.Error(), model) {
		t.Errorf("cached model, parse: %v", err)
	}
	// A model that is not there is the file's error, before any parsing.
	if _, err := recognise(missing, missing); !errors.Is(err, os.ErrNotExist) || errors.Is(err, errP) {
		t.Errorf("missing model: %v", err)
	}
	// A parsed model that the runner refuses is that refusal.
	parseModel = func([]byte) (*traineddata.Model, error) { return &traineddata.Model{}, nil }
	if _, err := recognise(model, missing); !errors.Is(err, errN) {
		t.Errorf("runner: %v", err)
	}
	// With a runner, a missing image is the file's error, and a junk one the
	// decoder's, named by its path.
	newRecognizer = func(*traineddata.Model) (*lstm.Recognizer, error) { return nil, nil }
	if _, err := recognise(model, missing); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing image: %v", err)
	}
	junk := filepath.Join(dir, "junk.png")
	if err := os.WriteFile(junk, []byte("junk"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := recognise(model, junk); !errors.Is(err, image.ErrFormat) || !strings.Contains(err.Error(), junk) {
		t.Errorf("junk image: %v", err)
	}
}

func TestMainReportsAndExits(t *testing.T) {
	oldExit, oldArgs, oldErr := osExit, os.Args, os.Stderr
	defer func() { osExit, os.Args, os.Stderr = oldExit, oldArgs, oldErr }()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stderr = w
	code := -1
	osExit = func(c int) { code = c }
	os.Args = []string{"ocrline", "--model", "/nonexistent.traineddata", "x.png"}
	main()
	w.Close()
	msg, _ := io.ReadAll(r)
	if code != 1 || !strings.HasPrefix(string(msg), "ocrline: ") {
		t.Errorf("exit %d, stderr %q", code, msg)
	}
	// Success does not exit.
	code = -1
	os.Args = []string{"ocrline", "--help"}
	main()
	if code != -1 {
		t.Errorf("--help exited with %d", code)
	}
}

func TestReadsALine(t *testing.T) {
	if _, err := modelcache.Path(); err != nil {
		t.Skipf("model unavailable offline: %v", err)
	}
	out, err := run("../../lstm/testdata/lines/line01.png")
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(out) != "Hello, World! 12345" {
		t.Fatalf("got %q", out)
	}
	if _, err := run("../../lstm/testdata/lines/line01.txt"); err == nil {
		t.Error("a text file was decoded as an image")
	}
}
