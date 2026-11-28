// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"errors"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/image/font/gofont/goregular"
	"golang.org/x/image/font/opentype"
)

func TestInk(t *testing.T) {
	g := image.NewGray(image.Rect(0, 0, 10, 8))
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	if _, ok := ink(g); ok {
		t.Error("a blank image has an ink box")
	}
	g.Pix[2*g.Stride+3] = 0
	g.Pix[5*g.Stride+7] = 0
	box, ok := ink(g)
	if !ok || box != image.Rect(3, 2, 8, 6) {
		t.Errorf("box %v %v", box, ok)
	}
	// A single pixel in the corner is a box of one.
	h := image.NewGray(image.Rect(0, 0, 3, 3))
	for i := range h.Pix {
		h.Pix[i] = 255
	}
	h.Pix[0] = 0
	if box, ok := ink(h); !ok || box != image.Rect(0, 0, 1, 1) {
		t.Errorf("corner: %v %v", box, ok)
	}
}

func TestRender(t *testing.T) {
	f, err := opentype.Parse(goregular.TTF)
	if err != nil {
		t.Fatal(err)
	}
	img, err := render(f, "Hello")
	if err != nil {
		t.Fatal(err)
	}
	if img.Bounds().Dy() != height || img.Bounds().Min != (image.Point{}) {
		t.Errorf("bounds %v", img.Bounds())
	}
	box, ok := ink(img)
	if !ok || box.Dy() != height-2*pad {
		t.Errorf("ink %v", box)
	}
	// The margin is white and the pixels are binary.
	if box.Min.X != pad || box.Max.X != img.Bounds().Dx()-pad || box.Min.Y < pad-1 {
		t.Errorf("margin: ink %v in %v", box, img.Bounds())
	}
	for _, p := range img.Pix {
		if p != 0 && p != 255 {
			t.Fatalf("pixel %d", p)
		}
	}
	// A text with no ink never reaches the height.
	if _, err := render(f, " "); err == nil {
		t.Error("a blank text was rendered")
	}
}

func TestRunWritesImages(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "out")
	if err := run(dir, false); err != nil {
		t.Fatal(err)
	}
	for i := range lines {
		p := filepath.Join(dir, "line"+string(rune('0'+i/10))+string(rune('0'+i%10))+".png")
		f, err := os.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil || img.Bounds().Dy() != height {
			t.Errorf("%s: %v %v", p, err, img.Bounds())
		}
		if _, err := os.Stat(p[:len(p)-4] + ".txt"); err == nil {
			t.Errorf("%s: an oracle was recorded without -record", p)
		}
	}
	// The directory cannot be made under a file.
	if err := run(filepath.Join(dir, "line00.png", "x"), false); err == nil {
		t.Error("an impossible directory was accepted")
	}
	// Recording needs tesseract: an absent one is an error, not silence.
	t.Setenv("PATH", t.TempDir())
	if err := run(dir, true); err == nil || !strings.Contains(err.Error(), "tesseract") {
		t.Errorf("recording without tesseract: %v", err)
	}
}

func TestRunRefusals(t *testing.T) {
	oldLines, oldTess := lines, tesseract
	t.Cleanup(func() { lines, tesseract = oldLines, oldTess })

	// A line that cannot be rendered is named.
	lines = []string{" "}
	err := run(t.TempDir(), false)
	if err == nil || !strings.Contains(err.Error(), `" "`) {
		t.Errorf("blank line: %v", err)
	}

	lines = []string{"Hi"}
	if os.Geteuid() != 0 {
		ro := filepath.Join(t.TempDir(), "ro")
		if err := os.Mkdir(ro, 0o500); err != nil {
			t.Fatal(err)
		}
		if err := run(ro, false); err == nil {
			t.Error("an image was written into a read-only directory")
		}
	}

	// With a recorder, the oracle is written next to the image.
	dir := t.TempDir()
	tesseract = func(string) ([]byte, error) { return []byte("Hi\n"), nil }
	if err := run(dir, true); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "line00.txt")); string(b) != "Hi\n" {
		t.Errorf("oracle %q", b)
	}
	// An oracle that cannot be written is an error.
	dir = t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "line00.txt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := run(dir, true); err == nil {
		t.Error("an unwritable oracle was accepted")
	}
}

func TestMust(t *testing.T) {
	if must(7, nil) != 7 {
		t.Error("must changed its value")
	}
	boom := errors.New("boom")
	defer func() {
		if r := recover(); r != boom {
			t.Errorf("panicked with %v", r)
		}
	}()
	must(0, boom)
	t.Error("must did not panic")
}
