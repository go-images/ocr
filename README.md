# go-images/ocr

Pure-Go (CGO=0) reader for Tesseract LSTM models: a page image in, words with
boxes out (text or hOCR), with no C library and no dictionary.

## What works

- Pages of one or two columns, read in order: Otsu binarisation, deskew,
  connected components, size filter, run-length smearing and X-Y cut
  (`layout`). Page segmentation modes 3 (columns), 6 (one block) and 7 (one
  line).
- Words with a box, baseline and confidence, as a Go value
  (`ocr.Recognize`, `ocr.RecognizePage`) or as hOCR (`ocr.WriteHOCR`,
  `ocrpage --hocr`).
- Beam search over the recoder's code space (`lstm.DecodeBeam`), which closes
  the one line the greedy decode got wrong: all 10 recorded lines now equal
  `tesseract --psm 7`.
- English `tessdata_fast` (int8) and `tessdata_best` (float) models. The int8
  dot product is `go-simd/int8dot`: its integer sum is exact, so the result is
  bit-identical to the scalar loop (error bound zero).
- Hostile-input bounds: a page megapixel cap, and limits on components, lines,
  cuts, words, network columns and beam steps, all refusals (`ErrLimit`); a
  `context` deadline is checked before every line. Every dimension of a model
  is bounded before it is multiplied. The parsers, the layout and the page path
  are fuzzed.

## What does not work

- Tables, mixed scripts, vertical text, pages with more than two columns read
  as such, and a dictionary (beam search only, no word list).
- The PDF pipeline: no PDF reader, no text layer and no searchable-PDF output
  yet, so a scanned PDF cannot be read end to end.

## Use

```go
rec, _ := lstm.New(model)
page, err := ocr.Recognize(ctx, rec, img, ocr.Options{PSM: ocr.PSMAuto})
for _, w := range page.Words {
	fmt.Println(w.Text, w.Box, w.Conf)
}
```

```
ocrpage [--model eng.traineddata] [--psm 3|6|7] [--hocr] [--timeout 3m] page.png
```

## Limits and budgets

| bound | default | where |
|---|---|---|
| page size | 64 megapixels (**16 on js/wasm**) | `layout.Limits.MaxPixels` |
| connected components | 262144 | `layout.Limits.MaxComponents` |
| lines | 4096 | `layout.Limits.MaxLines` |
| X-Y cuts | 1024 | `layout.Limits.MaxCuts` |
| layout working memory | 2.77 bytes per pixel | measured (`TestAnalyzePeakHeapPerPixel`) |
| run time of `ocrpage` | 3 minutes | `--timeout`, `0` for none |

The layout works in grey, one byte per pixel (page, ink mask, smeared mask);
the Otsu level is read in place (`images.OtsuThresholdGray`), so no RGBA copy
is made. On a tilted page, the worst case, the heap peak above the input is
2.77 bytes per pixel (6.00 before), 177 MiB at 64 megapixels. A page
with too little ink to measure a skew on is not straightened, and a turn that
would lose ink is not made.

CI builds and tests `GOARCH=386`, vets and builds `GOOS=js GOARCH=wasm`, fuzzes
each parser and the page path for 30 seconds, and runs govulncheck.

Without `--model` the pinned `tessdata_fast` English model is downloaded once
and checked against its SHA-256.

## Packages

- `traineddata`: container, unicharset, recoder and network parser.
- `lstm`: Input, Convolve, Maxpool, Reconfig, LSTM, FullyConnected, Softmax;
  greedy and beam decoders.
- `layout`: page analysis (components come from `go-images/images`).
- `cmd/ocrline`, `cmd/ocrpage`: command lines for a line and for a page.

## Accuracy

Line level (tesseract 5.5.4, tessdata_fast eng 4.1.0, `--psm 7`): 10 of 10
recorded lines identical.

Page level, five synthetic pages (Go Regular, one and two columns, one skewed
by 1.5 degrees), against the text the pages hold, `tesseract --psm 3` beside
this package (`go test -run TestAgainstTesseract -v .`):

| page       | ours CER | ours WER | tesseract CER | tesseract WER |
|------------|---------:|---------:|--------------:|--------------:|
| prose1     |    0.00% |    0.00% |         0.00% |         0.00% |
| invoice1   |    0.69% |    3.51% |         0.35% |         1.75% |
| paragraphs |    0.00% |    0.00% |         0.00% |         0.00% |
| columns2   |    0.00% |    0.00% |        42.89% |        45.92% |
| skew2      |    0.22% |    2.15% |         0.00% |         0.00% |

The pages are synthetic and clean; this is not a measure on scans. Tesseract's
`columns2` figure is its own reading order merging the two columns on this
page, not a recogniser error. Timing against tesseract is not yet measured.

Licence: BSD-3-Clause; ported files are Apache-2.0 (see NOTICE).
