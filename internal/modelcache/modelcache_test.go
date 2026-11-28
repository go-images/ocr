// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package modelcache

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func sumOf(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func server(t *testing.T, status int, body []byte) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var hits atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(status)
		w.Write(body)
	}))
	t.Cleanup(s.Close)
	return s, &hits
}

func TestDir(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", "")
	d, err := Dir()
	if err != nil || filepath.Base(d) != "go-ocr" {
		t.Fatalf("Dir = %q, %v", d, err)
	}
	base, _ := os.UserCacheDir()
	if filepath.Dir(d) != base {
		t.Errorf("Dir %q is not under %q", d, base)
	}
	t.Setenv("HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	if d, err := Dir(); err == nil {
		t.Errorf("no home, no error: %q", d)
	}
	if p, err := Path(); err == nil {
		t.Errorf("Path without a cache dir: %q", p)
	}
}

func TestVerify(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, n int) (string, string) {
		p := filepath.Join(dir, name)
		b := []byte(strings.Repeat("a", n))
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return p, sumOf(b)
	}
	const limit = 10
	for _, c := range []struct {
		n    int
		want bool
	}{{0, true}, {limit - 1, true}, {limit, true}, {limit + 1, false}, {limit + 5, false}} {
		p, sum := write("f", c.n)
		got, err := verify(p, sum, limit)
		if err != nil || got != c.want {
			t.Errorf("%d bytes with their own digest: %v, %v; want %v", c.n, got, err, c.want)
		}
	}
	p, _ := write("g", 3)
	if ok, err := verify(p, sumOf([]byte("other")), limit); ok || err != nil {
		t.Errorf("wrong digest: %v, %v", ok, err)
	}
	if ok, err := verify(filepath.Join(dir, "missing"), "", limit); ok || err == nil {
		t.Errorf("missing file: %v, %v", ok, err)
	}
	if ok, err := verify(filepath.Join(dir, "missing"), sumOf(nil), limit); ok || err == nil {
		t.Errorf("missing file with the digest of nothing: %v, %v", ok, err)
	}
	if ok, err := verify(dir, sumOf(nil), limit); ok || err == nil {
		t.Errorf("a directory: %v, %v", ok, err)
	}
}

func TestDownload(t *testing.T) {
	body := []byte("model bytes")
	good := sumOf(body)
	dir := t.TempDir()

	s, _ := server(t, 200, body)
	p := filepath.Join(dir, "sub", "m")
	if err := download(p, s.URL, good, int64(len(body))); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(p); string(got) != string(body) {
		t.Errorf("stored %q", got)
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "sub", "dl-*")); len(left) != 0 {
		t.Errorf("temporary files left: %v", left)
	}

	// One byte more than the limit is refused; the limit itself is not.
	if err := download(filepath.Join(dir, "a"), s.URL, good, int64(len(body))-1); err == nil || !strings.Contains(err.Error(), "size limit") {
		t.Errorf("oversize: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "a")); err == nil {
		t.Error("an oversize download was stored")
	}
	if err := download(filepath.Join(dir, "b"), s.URL, good, int64(len(body))); err != nil {
		t.Errorf("exact size: %v", err)
	}
	if err := download(filepath.Join(dir, "c"), s.URL, sumOf([]byte("x")), 100); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Errorf("wrong digest: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "c")); err == nil {
		t.Error("a download with the wrong digest was stored")
	}

	bad, _ := server(t, 404, []byte("nope"))
	if err := download(filepath.Join(dir, "d"), bad.URL, sumOf([]byte("nope")), 100); err == nil || !strings.Contains(err.Error(), "404") {
		t.Errorf("404: %v", err)
	}
	if err := download(filepath.Join(dir, "e"), "http://127.0.0.1:1/", good, 100); err == nil {
		t.Error("an unreachable server was accepted")
	}
	// The parent cannot be created under a file.
	if err := download(filepath.Join(dir, "b", "x", "m"), s.URL, good, 100); err == nil {
		t.Error("an impossible directory was accepted")
	}
	// The temporary file cannot be created in a read-only directory.
	ro := filepath.Join(dir, "ro")
	if err := os.Mkdir(ro, 0o500); err != nil {
		t.Fatal(err)
	}
	if os.Geteuid() != 0 {
		if err := download(filepath.Join(ro, "m"), s.URL, good, 100); err == nil {
			t.Error("a read-only directory was accepted")
		}
	}
}

func TestPathIn(t *testing.T) {
	body := []byte("model bytes")
	sum := sumOf(body)
	dir := t.TempDir()
	s, hits := server(t, 200, body)

	p, err := pathIn(dir, s.URL, sum, 100)
	if err != nil || hits.Load() != 1 {
		t.Fatalf("first call: %v, %d hits", err, hits.Load())
	}
	if got, _ := os.ReadFile(p); string(got) != string(body) {
		t.Fatalf("stored %q", got)
	}
	// Cached and valid: no request.
	if p2, err := pathIn(dir, s.URL, sum, 100); err != nil || p2 != p || hits.Load() != 1 {
		t.Errorf("cached call: %q, %v, %d hits", p2, err, hits.Load())
	}
	// Corrupted: fetched again.
	if err := os.WriteFile(p, []byte("rot"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := pathIn(dir, s.URL, sum, 100); err != nil || hits.Load() != 2 {
		t.Errorf("repair: %v, %d hits", err, hits.Load())
	}
	if got, _ := os.ReadFile(p); string(got) != string(body) {
		t.Errorf("not repaired: %q", got)
	}
	// Not cached and unreachable.
	if p, err := pathIn(t.TempDir(), "http://127.0.0.1:1/", sum, 100); p != "" || !errors.Is(err, ErrOffline) {
		t.Errorf("offline: %q, %v", p, err)
	}
}
