// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"image"
	"image/png"
	"os"
	"path/filepath"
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
	if err := run(dir, true); err == nil {
		t.Error("recording without tesseract succeeded")
	}
}
