// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Command ocrline reads one line of text from an image with a Tesseract LSTM
// model (a .traineddata file, int8 "fast" or float "best"), in pure Go. The
// line is decoded greedily (no beam search, no dictionary).
//
//	ocrline [--model eng.traineddata] line.png
//
// Without --model the English tessdata_fast model is downloaded once, checked
// against a pinned SHA-256 and cached under the user cache directory.
package main

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	_ "image/gif"  // register decoders
	_ "image/jpeg" //
	_ "image/png"  //
	"io"
	"os"

	"github.com/spf13/cobra"

	"github.com/go-images/ocr/internal/modelcache"
	"github.com/go-images/ocr/lstm"
	"github.com/go-images/ocr/traineddata"
)

// maxImageBytes bounds the file read from disk.
const (
	maxImageBytes  = 64 << 20
	maxImagePixels = 1 << 27 // decoded size is bounded before allocating it
)

var osExit = os.Exit

func main() {
	if err := RootCmd().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, "ocrline:", err)
		osExit(1)
	}
}

// RootCmd builds the command.
func RootCmd() *cobra.Command {
	var model string
	cmd := &cobra.Command{
		Use:           "ocrline [flags] <image>",
		Short:         "Read one line of text from an image with a Tesseract LSTM model",
		Args:          cobra.ExactArgs(1),
		SilenceUsage:  true,
		SilenceErrors: true,
		RunE: func(cmd *cobra.Command, args []string) error {
			text, err := recognise(model, args[0])
			if err != nil {
				return err
			}
			fmt.Fprintln(cmd.OutOrStdout(), text)
			return nil
		},
	}
	cmd.Flags().StringVarP(&model, "model", "m", "", "path of a .traineddata file (default: English tessdata_fast, downloaded and cached)")
	return cmd
}

// The three steps that need a model, as variables so that a test can make
// each one fail on its own.
var (
	cachedModel   = modelcache.Path
	parseModel    = traineddata.Parse
	newRecognizer = lstm.New
)

func recognise(model, imgPath string) (string, error) {
	if model == "" {
		p, err := cachedModel()
		if err != nil {
			return "", err
		}
		model = p
	}
	data, err := readLimited(model, traineddata.MaxFileSize)
	if err != nil {
		return "", err
	}
	m, err := parseModel(data)
	if err != nil {
		return "", fmt.Errorf("%s: %w", model, err)
	}
	r, err := newRecognizer(m)
	if err != nil {
		return "", err
	}
	raw, err := readLimited(imgPath, maxImageBytes)
	if err != nil {
		return "", err
	}
	// A header that does not decode is refused here: the size check below reads
	// cfg, and a decoder registered later may fail DecodeConfig yet succeed in
	// Decode, which would let an unmeasured image through.
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return "", fmt.Errorf("%s: %w", imgPath, err)
	}
	if int64(cfg.Width)*int64(cfg.Height) > maxImagePixels {
		return "", fmt.Errorf("%s: %dx%d pixels exceed the limit of %d", imgPath, cfg.Width, cfg.Height, maxImagePixels)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return "", fmt.Errorf("%s: %w", imgPath, err)
	}
	return r.Recognize(img)
}

func readLimited(path string, limit int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, errors.New(path + ": file too large")
	}
	return b, nil
}
