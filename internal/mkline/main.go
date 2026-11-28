// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Command mkline renders the oracle line images and records what the
// tesseract CLI reads on them.
//
//	go run ./internal/mkline -out lstm/testdata/lines            # images only
//	go run ./internal/mkline -out lstm/testdata/lines -record    # + tesseract --psm 7
//
// Every image is binary (0/255) and cropped to its ink box plus a 4-pixel
// margin (Tesseract's kImagePadding), 36 pixels high in all: so Tesseract's
// crop of the line is the whole image and neither side rescales it. The
// recorded .txt is the oracle; it is committed, and the test needs no
// tesseract.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"

	"golang.org/x/image/font"
	"golang.org/x/image/font/gofont/goregular"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
)

const (
	pad    = 4
	height = 36 // network input height
)

var lines = []string{
	"The quick brown fox jumps over the lazy dog",
	"Hello, World! 12345",
	"Pack my box with five dozen liquor jugs.",
	"Invoice No. 2024-0017 due 30/11/2026",
	"Sphinx of black quartz, judge my vow",
	"email: someone@example.org",
	"(a+b)*c = 42% of 7,500 euros",
	"Optical character recognition in pure Go",
	"Portable Document Format",
	"Tesseract LSTM line recogniser",
}

func main() {
	out := flag.String("out", "lstm/testdata/lines", "output directory")
	record := flag.Bool("record", false, "run tesseract --psm 7 -l eng and write the .txt oracle")
	flag.Parse()
	if err := run(*out, *record); err != nil {
		fmt.Fprintln(os.Stderr, "mkline:", err)
		os.Exit(1)
	}
}

func run(dir string, record bool) error {
	// A directory that cannot be made is reported by the first WriteFile.
	_ = os.MkdirAll(dir, 0o755)
	f := must(opentype.Parse(goregular.TTF)) // the embedded font parses
	for i, s := range lines {
		img, err := render(f, s)
		if err != nil {
			return fmt.Errorf("%q: %w", s, err)
		}
		base := filepath.Join(dir, fmt.Sprintf("line%02d", i))
		var buf bytes.Buffer
		must(0, png.Encode(&buf, img)) // a bytes.Buffer does not fail
		if err := os.WriteFile(base+".png", buf.Bytes(), 0o644); err != nil {
			return err
		}
		if record {
			txt, err := tesseract(base + ".png")
			if err != nil {
				return fmt.Errorf("tesseract: %w", err)
			}
			if err := os.WriteFile(base+".txt", txt, 0o644); err != nil {
				return err
			}
		}
		fmt.Printf("%s %dx%d\n", base, img.Bounds().Dx(), img.Bounds().Dy())
	}
	return nil
}

// tesseract reads one line image with the tesseract CLI; a variable so that a
// test needs no tesseract.
var tesseract = func(png string) ([]byte, error) {
	return exec.Command("tesseract", png, "stdout", "--psm", "7", "-l", "eng").Output()
}

// must returns v, or panics with err: for a call that cannot fail.
func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// render finds a font size whose ink box is height-2*pad rows tall.
func render(f *opentype.Font, s string) (*image.Gray, error) {
	for size := 12.0; size < 90; size += 0.25 {
		face := must(opentype.NewFace(f, &opentype.FaceOptions{Size: size, DPI: 72, Hinting: font.HintingNone}))
		w := int(font.MeasureString(face, s)>>6) + 40
		canvas := image.NewGray(image.Rect(0, 0, w, int(size*2)+20))
		for i := range canvas.Pix {
			canvas.Pix[i] = 255
		}
		d := font.Drawer{Dst: canvas, Src: image.NewUniform(color.Gray{0}), Face: face, Dot: fixed.P(20, int(size*1.5))}
		d.DrawString(s)
		for i, p := range canvas.Pix { // binarise
			if p < 128 {
				canvas.Pix[i] = 0
			} else {
				canvas.Pix[i] = 255
			}
		}
		box, ok := ink(canvas)
		if !ok || box.Dy() != height-2*pad {
			continue
		}
		box = image.Rect(box.Min.X-pad, box.Min.Y-pad, box.Max.X+pad, box.Max.Y+pad)
		out := image.NewGray(image.Rect(0, 0, box.Dx(), box.Dy()))
		for y := 0; y < box.Dy(); y++ {
			for x := 0; x < box.Dx(); x++ {
				out.Pix[y*out.Stride+x] = 255
				if image.Pt(box.Min.X+x, box.Min.Y+y).In(canvas.Bounds()) {
					out.Pix[y*out.Stride+x] = canvas.Pix[(box.Min.Y+y)*canvas.Stride+box.Min.X+x]
				}
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("no size gives an ink height of %d", height-2*pad)
}

func ink(g *image.Gray) (image.Rectangle, bool) {
	box := image.Rectangle{Min: image.Pt(1<<30, 1<<30), Max: image.Pt(-1, -1)}
	b := g.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			if g.Pix[y*g.Stride+x] == 0 {
				box.Min.X, box.Min.Y = min(box.Min.X, x), min(box.Min.Y, y)
				box.Max.X, box.Max.Y = max(box.Max.X, x+1), max(box.Max.Y, y+1)
			}
		}
	}
	return box, box.Max.X >= 0
}
