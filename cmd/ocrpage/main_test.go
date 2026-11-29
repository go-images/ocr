// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/go-images/ocr"
	"github.com/go-images/ocr/internal/modelcache"
	"github.com/go-images/ocr/lstm"
	"github.com/go-images/ocr/traineddata"
)

const page = "../../testdata/pages/invoice1.png"

func model(t *testing.T) string {
	t.Helper()
	p, err := modelcache.Path()
	if err != nil {
		t.Skipf("model unavailable offline: %v", err)
	}
	return p
}

func run(t *testing.T, args ...string) (string, error) {
	t.Helper()
	var out, errb bytes.Buffer
	cmd := RootCmd()
	cmd.SetArgs(args)
	cmd.SetOut(&out)
	cmd.SetErr(&errb)
	err := cmd.Execute()
	return out.String(), err
}

// A page that cannot be read is an error and prints nothing.
func TestUnreadablePageIsAnErrorWithNoOutput(t *testing.T) {
	m := model(t)
	junk := filepath.Join(t.TempDir(), "junk.png")
	if err := os.WriteFile(junk, []byte("not an image"), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := run(t, "--model", m, junk)
	if err == nil {
		t.Fatal("no error for a file that is not an image")
	}
	if out != "" {
		t.Errorf("output on error: %q", out)
	}
}

func TestDefaultTimeout(t *testing.T) {
	f := RootCmd().Flags().Lookup("timeout")
	if f == nil || f.DefValue != DefaultTimeout.String() || DefaultTimeout < time.Minute || DefaultTimeout > 10*time.Minute {
		t.Fatalf("--timeout default = %+v, want %v", f, DefaultTimeout)
	}
	// With the default, the context handed to the run has a deadline about
	// DefaultTimeout away; with 0 it has none.
	ctx, cancel := withTimeout(context.Background(), DefaultTimeout)
	defer cancel()
	dl, ok := ctx.Deadline()
	if !ok || time.Until(dl) < DefaultTimeout-10*time.Second || time.Until(dl) > DefaultTimeout {
		t.Errorf("deadline = %v, %v", dl, ok)
	}
	ctx0, cancel0 := withTimeout(context.Background(), 0)
	defer cancel0()
	if _, ok := ctx0.Deadline(); ok {
		t.Error("--timeout 0 must mean no deadline")
	}
}

func TestText(t *testing.T) {
	out, err := run(t, "-m", model(t), page)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out, "Invoice No. 2024-") || !strings.Contains(out, "\nCustomer: Alice Martin, 12 rue de la Paix, 75002 Paris\n") || !strings.HasSuffix(out, "thank you.\n") {
		t.Errorf("text:\n%s", out)
	}
}

func TestHOCR(t *testing.T) {
	out, err := run(t, "-m", model(t), "--hocr", "--psm", "6", "--timeout", "1m", page)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "class='ocr_page'") || !strings.Contains(out, "class='ocrx_word'") {
		t.Errorf("hocr:\n%s", out)
	}
}

func TestTextLayout(t *testing.T) {
	p := &ocr.Page{Words: []ocr.Word{
		{Text: "a"}, {Text: "b"}, {Text: "c", Line: 1}, {Text: "d", Line: 2, Block: 1},
	}}
	if got := text(p); got != "a b\nc\n\nd\n" {
		t.Errorf("%q", got)
	}
	if got := text(&ocr.Page{}); got != "" {
		t.Errorf("empty page: %q", got)
	}
}

// ihdrOnly is a PNG signature and a valid IHDR (8-bit grey) and nothing else.
func ihdrOnly(w, h uint32) []byte {
	b := []byte("\x89PNG\r\n\x1a\n")
	b = binary.BigEndian.AppendUint32(b, 13)
	chunk := []byte("IHDR")
	chunk = binary.BigEndian.AppendUint32(chunk, w)
	chunk = binary.BigEndian.AppendUint32(chunk, h)
	chunk = append(chunk, 8, 0, 0, 0, 0)
	b = append(b, chunk...)
	return binary.BigEndian.AppendUint32(b, crc32.ChecksumIEEE(chunk))
}

func TestRefusals(t *testing.T) {
	m := model(t)
	dir := t.TempDir()
	junk := filepath.Join(dir, "junk.png")
	if err := os.WriteFile(junk, []byte("not an image"), 0o644); err != nil {
		t.Fatal(err)
	}
	huge := filepath.Join(dir, "huge.png")
	if err := os.WriteFile(huge, ihdrOnly(9000, 9000), 0o644); err != nil {
		t.Fatal(err)
	}
	// A header that decodes, with no image data after it.
	trunc := filepath.Join(dir, "trunc.png")
	if err := os.WriteFile(trunc, ihdrOnly(8, 8), 0o644); err != nil {
		t.Fatal(err)
	}
	big := filepath.Join(dir, "big.png")
	bf, err := os.Create(big)
	if err != nil {
		t.Fatal(err)
	}
	if err := bf.Truncate(maxImageBytes + 1); err != nil {
		t.Fatal(err)
	}
	bf.Close()
	bigModel := filepath.Join(dir, "big.traineddata")
	f, err := os.Create(bigModel)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(traineddata.MaxFileSize + 1); err != nil {
		t.Fatal(err)
	}
	f.Close()
	none := filepath.Join(dir, "none")
	cases := []struct {
		name string
		args []string
		want string
	}{
		{"no argument", []string{"-m", m}, "accepts 1 arg"},
		{"missing image", []string{"-m", m, none}, "no such file"},
		{"image is a directory", []string{"-m", m, dir}, "is a directory"},
		{"junk image", []string{"-m", m, junk}, "header: image: unknown format"},
		{"truncated image", []string{"-m", m, trunc}, "unexpected EOF"},
		{"huge image", []string{"-m", m, huge}, "exceed the limit"},
		{"oversize image", []string{"-m", m, big}, "file too large"},
		{"missing model", []string{"-m", none, page}, "no such file"},
		{"junk model", []string{"-m", junk, page}, "junk.png"},
		{"oversize model", []string{"-m", bigModel, page}, "file too large"},
		{"bad psm", []string{"-m", m, "--psm", "42", page}, "segmentation mode"},
		{"negative timeout", []string{"-m", m, "--timeout=-1s", page}, "must not be negative"},
		{"unknown flag", []string{"--nope", page}, "unknown flag"},
		{"deadline", []string{"-m", m, "--timeout", "1ns", page}, "deadline exceeded"},
	}
	for _, c := range cases {
		out, err := run(t, c.args...)
		if err == nil {
			t.Errorf("%s: accepted, output %q", c.name, out)
		} else if !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %q lacks %q", c.name, err, c.want)
		}
	}
	if _, err := run(t, "-m", m, "--timeout", "1ns", page); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("deadline: %v", err)
	}
}

func TestSeams(t *testing.T) {
	m := model(t)
	boom := errors.New("boom")
	oc, op, on := cachedModel, parseModel, newRecognizer
	defer func() { cachedModel, parseModel, newRecognizer = oc, op, on }()

	cachedModel = func() (string, error) { return "", boom }
	if _, err := run(t, page); !errors.Is(err, boom) {
		t.Errorf("cache: %v", err)
	}
	cachedModel = func() (string, error) { return m, nil }
	if out, err := run(t, page); err != nil || out == "" {
		t.Errorf("default model: %v %q", err, out)
	}
	parseModel = func([]byte) (*traineddata.Model, error) { return nil, boom }
	if _, err := run(t, page); !errors.Is(err, boom) {
		t.Errorf("parse: %v", err)
	}
	parseModel = op
	newRecognizer = func(*traineddata.Model) (*lstm.Recognizer, error) { return nil, boom }
	if _, err := run(t, page); !errors.Is(err, boom) {
		t.Errorf("recogniser: %v", err)
	}
}

func TestMain(m *testing.M) {
	// main's error path, with exit replaced.
	code := 0
	osExit = func(c int) { code = c }
	saved := os.Args
	os.Args = []string{"ocrpage"}
	main()
	os.Args = saved
	if code != 1 {
		os.Stderr.WriteString("main did not exit 1 on a missing argument\n")
		os.Exit(1)
	}
	osExit = os.Exit
	os.Exit(m.Run())
}
