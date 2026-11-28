// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"bytes"
	"os"
	"strings"
	"testing"

	"github.com/go-images/ocr/internal/modelcache"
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
