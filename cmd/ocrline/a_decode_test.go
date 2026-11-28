// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package main

import (
	"errors"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-images/ocr/lstm"
	"github.com/go-images/ocr/traineddata"
)

// Two formats that disagree with themselves: ocrfake has a header that does not
// decode (DecodeConfig fails) and data that does; ocrbad has a good header and
// data that does not decode. The file name sorts first so that a guard whose
// removal would crash the run is held by these assertions, not by the crash.
var (
	errFakeConfig = errors.New("fake: no config")
	errFakeData   = errors.New("fake: no data")
)

func init() {
	image.RegisterFormat("ocrfake", "OCRFAKE", func(io.Reader) (image.Image, error) {
		return image.NewGray(image.Rect(0, 0, 1, 1)), nil
	}, func(io.Reader) (image.Config, error) {
		return image.Config{}, errFakeConfig
	})
	image.RegisterFormat("ocrbad", "OCRBAD", func(io.Reader) (image.Image, error) {
		return nil, errFakeData
	}, func(io.Reader) (image.Config, error) {
		return image.Config{Width: 1, Height: 1}, nil
	})
}

// recogniseSafely is recognise with a panic turned into an error.
func recogniseSafely(model, img string) (s string, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("PANIC: %v", r)
		}
	}()
	return recognise(model, img)
}

func TestDecodeFailuresAreRefused(t *testing.T) {
	oldC, oldP, oldN := cachedModel, parseModel, newRecognizer
	t.Cleanup(func() { cachedModel, parseModel, newRecognizer = oldC, oldP, oldN })
	parseModel = func([]byte) (*traineddata.Model, error) { return &traineddata.Model{}, nil }
	newRecognizer = func(*traineddata.Model) (*lstm.Recognizer, error) { return nil, nil }
	dir := t.TempDir()
	model := filepath.Join(dir, "m.traineddata")
	fake := filepath.Join(dir, "fake.img")
	bad := filepath.Join(dir, "bad.img")
	for p, b := range map[string]string{model: "m", fake: "OCRFAKE", bad: "OCRBAD"} {
		if err := os.WriteFile(p, []byte(b), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Review finding 7: a failing DecodeConfig must not get past the size check.
	_, err := recogniseSafely(model, fake)
	if !errors.Is(err, errFakeConfig) || !strings.Contains(err.Error(), fake) {
		t.Errorf("a failing DecodeConfig: %v", err)
	}
	// A failing Decode is refused too, by name.
	_, err = recogniseSafely(model, bad)
	if !errors.Is(err, errFakeData) || !strings.Contains(err.Error(), bad) {
		t.Errorf("a failing Decode: %v", err)
	}
}
