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
	return pathIn(dir, URL, SHA256, MaxBytes)
}

// pathIn is Path with the pinned URL, digest and size limit as parameters.
func pathIn(dir, url, sum string, limit int64) (string, error) {
	p := filepath.Join(dir, "eng-tessdata_fast-4.1.0.traineddata")
	if ok, _ := verify(p, sum, limit); ok {
		return p, nil
	}
	if err := download(p, url, sum, limit); err != nil {
		return "", fmt.Errorf("%w: %v", ErrOffline, err)
	}
	return p, nil
}

func verify(p, sum string, limit int64) (bool, error) {
	// A file that did not open is a nil *os.File, whose Read fails with
	// os.ErrInvalid: both errors are joined, and either one refuses the file.
	f, openErr := os.Open(p)
	defer f.Close()
	h := sha256.New()
	n, readErr := io.Copy(h, io.LimitReader(f, limit+1))
	err := errors.Join(openErr, readErr)
	return err == nil && n <= limit && hex.EncodeToString(h.Sum(nil)) == sum, err
}

// errIf is an error built from format when cond holds, else nil.
func errIf(cond bool, format string, a ...any) error {
	if cond {
		return fmt.Errorf(format, a...)
	}
	return nil
}

func download(p, url, sum string, limit int64) error {
	// A directory that cannot be made is reported by CreateTemp below.
	_ = os.MkdirAll(filepath.Dir(p), 0o755)
	cl := &http.Client{Timeout: 2 * time.Minute}
	resp, err := cl.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	tmp, err := os.CreateTemp(filepath.Dir(p), "dl-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	h := sha256.New()
	n, copyErr := io.Copy(io.MultiWriter(tmp, h), io.LimitReader(resp.Body, limit+1))
	got := hex.EncodeToString(h.Sum(nil))
	if err := errors.Join(copyErr, tmp.Close(),
		errIf(n > limit, "download exceeds the size limit"),
		errIf(got != sum, "digest mismatch: got %s", got)); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), p)
}
