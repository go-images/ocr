// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Command mkpages writes the synthetic pages of the end-to-end comparison and
// the text they hold:
//
//	mkpages <dir>        # <dir>/<name>.png and <dir>/<name>.txt
//
// The pages are deterministic, so the committed ones can be checked against a
// fresh run.
package main

import (
	"bytes"
	"fmt"
	"image/png"
	"os"
	"path/filepath"

	"github.com/spf13/cobra"

	"github.com/go-images/ocr/internal/pagegen"
)

var osExit = os.Exit

func main() {
	if err := RootCmd().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, "mkpages:", err)
		osExit(1)
	}
}

// RootCmd builds the command.
func RootCmd() *cobra.Command {
	return &cobra.Command{
		Use:           "mkpages <dir>",
		Short:         "Write the synthetic comparison pages and their text",
		Args:          cobra.ExactArgs(1),
		SilenceUsage:  true,
		SilenceErrors: true,
		RunE: func(cmd *cobra.Command, args []string) error {
			return run(args[0])
		},
	}
}

// The two steps that cannot fail on their own inputs, as variables so that a
// test can make each one fail.
var (
	pages     = pagegen.Set
	encodePNG = png.Encode
)

func run(dir string) error {
	docs, err := pages()
	if err != nil {
		return fmt.Errorf("pages: %w", err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("directory: %w", err)
	}
	for _, d := range docs {
		var buf bytes.Buffer
		if err := encodePNG(&buf, d.Image); err != nil {
			return fmt.Errorf("%s: encode: %w", d.Name, err)
		}
		if err := os.WriteFile(filepath.Join(dir, d.Name+".png"), buf.Bytes(), 0o644); err != nil {
			return fmt.Errorf("image: %w", err)
		}
		if err := os.WriteFile(filepath.Join(dir, d.Name+".txt"), []byte(d.Truth+"\n"), 0o644); err != nil {
			return fmt.Errorf("text: %w", err)
		}
	}
	return nil
}
