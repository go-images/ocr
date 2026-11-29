// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Command ocrpage reads the text of a page image with a Tesseract LSTM model, in
// pure Go: it finds the lines (columns, skew), reads each and prints the text, or
// hOCR with --hocr.
//
//	ocrpage [--model eng.traineddata] [--psm 3|6|7] [--hocr] [--timeout 3m] page.png
//
// --timeout (default 3m, 0 for none) is a deadline on the whole run: layout and
// recognition give up with its error.
//
// Without --model the English tessdata_fast model is downloaded once, checked
// against a pinned SHA-256 and cached under the user cache directory.
package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	_ "image/gif"  // register decoders
	_ "image/jpeg" //
	_ "image/png"  //
	"io"
	"os"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/go-images/ocr"
	"github.com/go-images/ocr/internal/modelcache"
	"github.com/go-images/ocr/layout"
	"github.com/go-images/ocr/lstm"
	"github.com/go-images/ocr/traineddata"
)

const (
	maxImageBytes  = 64 << 20
	maxImagePixels = layout.DefaultMaxPixels // the page limit of package layout; checked before decoding
)

var osExit = os.Exit

func main() {
	if err := RootCmd().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, "ocrpage:", err)
		osExit(1)
	}
}

// RootCmd builds the command.
func RootCmd() *cobra.Command {
	var (
		model   string
		psm     int
		hocr    bool
		timeout time.Duration
	)
	cmd := &cobra.Command{
		Use:           "ocrpage [flags] <image>",
		Short:         "Read the text of a page image with a Tesseract LSTM model",
		Args:          cobra.ExactArgs(1),
		SilenceUsage:  true,
		SilenceErrors: true,
		RunE: func(cmd *cobra.Command, args []string) error {
			if timeout < 0 {
				return errors.New("--timeout must not be negative")
			}
			ctx := cmd.Context()
			if ctx == nil {
				ctx = context.Background()
			}
			ctx, cancel := withTimeout(ctx, timeout)
			defer cancel()
			p, err := recognise(ctx, model, args[0], psm)
			if err != nil {
				return err
			}
			if hocr {
				return ocr.WriteHOCR(cmd.OutOrStdout(), p)
			}
			_, err = io.WriteString(cmd.OutOrStdout(), text(p))
			return err
		},
	}
	cmd.Flags().StringVarP(&model, "model", "m", "", "path of a .traineddata file (default: English tessdata_fast, downloaded and cached)")
	cmd.Flags().IntVar(&psm, "psm", ocr.PSMAuto, "page segmentation mode: 3 (columns), 6 (one block), 7 (one line)")
	cmd.Flags().BoolVar(&hocr, "hocr", false, "write hOCR instead of plain text")
	cmd.Flags().DurationVar(&timeout, "timeout", DefaultTimeout, "stop after this long (0: no limit)")
	return cmd
}

// DefaultTimeout bounds a run when --timeout is not given: well above the few
// seconds a real page takes, and above the worst case the default layout limits
// allow (about 70 s on a page built to be slow), so that no input keeps the
// program busy for much longer.
const DefaultTimeout = 3 * time.Minute

// withTimeout is ctx with a deadline d from now; zero means none.
func withTimeout(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	if d > 0 {
		return context.WithTimeout(ctx, d)
	}
	return ctx, func() {}
}

// text is the words of the page, a line per line, a blank line between blocks.
func text(p *ocr.Page) string {
	var sb strings.Builder
	for i, w := range p.Words {
		if i > 0 {
			switch prev := p.Words[i-1]; {
			case w.Block != prev.Block:
				sb.WriteString("\n\n")
			case w.Line != prev.Line:
				sb.WriteByte('\n')
			default:
				sb.WriteByte(' ')
			}
		}
		sb.WriteString(ocr.CleanText(w.Text))
	}
	if sb.Len() > 0 {
		sb.WriteByte('\n')
	}
	return sb.String()
}

// The three steps that need a model, as variables so that a test can make each
// one fail on its own.
var (
	cachedModel   = modelcache.Path
	parseModel    = traineddata.Parse
	newRecognizer = lstm.New
)

func recognise(ctx context.Context, model, imgPath string, psm int) (*ocr.Page, error) {
	if model == "" {
		p, err := cachedModel()
		if err != nil {
			return nil, err
		}
		model = p
	}
	data, err := readLimited(model, traineddata.MaxFileSize)
	if err != nil {
		return nil, err
	}
	m, err := parseModel(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", model, err)
	}
	r, err := newRecognizer(m)
	if err != nil {
		return nil, err
	}
	raw, err := readLimited(imgPath, maxImageBytes)
	if err != nil {
		return nil, err
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("%s: header: %w", imgPath, err)
	}
	if int64(cfg.Width)*int64(cfg.Height) > maxImagePixels {
		return nil, fmt.Errorf("%s: %dx%d pixels exceed the limit of %d", imgPath, cfg.Width, cfg.Height, maxImagePixels)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", imgPath, err)
	}
	return ocr.Recognize(ctx, r, img, ocr.Options{PSM: psm})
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
