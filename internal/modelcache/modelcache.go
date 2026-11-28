// Copyright 2026 The go-ocr authors. BSD-3-Clause.

// Package modelcache fetches the tessdata_fast English model used as the test
// oracle and caches it under os.UserCacheDir(). The model is never committed:
// the download is verified against a SHA-256 pinned here.
package modelcache

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

const (
	// URL is the tessdata_fast tag 4.1.0 English model (LSTM only, int8).
	URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata"
	// SHA256 is the digest of the file at URL.
	SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
	// MaxBytes bounds the download.
	MaxBytes = 64 << 20
)

// ErrOffline means the model is not cached and could not be downloaded.
var ErrOffline = errors.New("modelcache: model not cached and download failed")

// Dir returns the cache directory, refusing one inside a git work tree is the
// caller's job; os.UserCacheDir is never inside a repository.
func Dir() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "go-ocr"), nil
}

// Path returns the path of the cached model, downloading it first when
// missing or when its digest does not match.
func Path() (string, error) {
	dir, err := Dir()
	if err != nil {
		return "", err
	}
	p := filepath.Join(dir, "eng-tessdata_fast-4.1.0.traineddata")
	if ok, _ := verify(p); ok {
		return p, nil
	}
	if err := download(p); err != nil {
		return "", fmt.Errorf("%w: %v", ErrOffline, err)
	}
	return p, nil
}

func verify(p string) (bool, error) {
	f, err := os.Open(p)
	if err != nil {
		return false, err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, io.LimitReader(f, MaxBytes+1)); err != nil {
		return false, err
	}
	return hex.EncodeToString(h.Sum(nil)) == SHA256, nil
}

func download(p string) error {
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	cl := &http.Client{Timeout: 2 * time.Minute}
	resp, err := cl.Get(URL)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", URL, resp.Status)
	}
	tmp, err := os.CreateTemp(filepath.Dir(p), "dl-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmp, h), io.LimitReader(resp.Body, MaxBytes+1))
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if n > MaxBytes {
		return errors.New("download exceeds the size limit")
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != SHA256 {
		return fmt.Errorf("digest mismatch: got %s", got)
	}
	return os.Rename(tmp.Name(), p)
}
