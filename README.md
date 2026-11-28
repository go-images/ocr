# go-images/ocr

Pure-Go (CGO=0) reader for Tesseract LSTM models: parse a `.traineddata` file
and recognise one line of text, with no C library and no dictionary.

## What works (v0.1.0)

- Single-line recognition (the equivalent of `--psm 7`), greedy CTC decode.
- English `tessdata_fast` (int8) and `tessdata_best` (float) models, both
  accepted by the run budget: at the widest admissible line (65536 pixels)
  `tessdata_best` costs 27 % of the work budget and 19 % of the element budget,
  `tessdata_fast` 9 % and 17 %.
- Hostile-input bounds: every dimension of a model is bounded before it is
  multiplied, the cost of a run is planned before anything is allocated, and
  the budget (`lstm.Limits`: `MaxWork`, `MaxTotalElems`) is configurable
  through `lstm.NewWithLimits`. The parsers are fuzzed.

## What does not work yet

- Page layout analysis (one image is one line).
- Beam search and dictionary (greedy decode only).
- The PDF text layer, so no searchable-PDF output.

## Packages

- `traineddata`: container, unicharset, recoder and network parser.
- `lstm`: Input, Convolve, Maxpool, Reconfig, LSTM, FullyConnected, Softmax.
- `cmd/ocrline`: `ocrline [--model eng.traineddata] line.png`; without
  `--model` the pinned `tessdata_fast` English model is downloaded once and
  checked against its SHA-256.

## Accuracy

Oracle (tesseract 5.5.4, tessdata_fast eng 4.1.0): 9 of 10 recorded lines are
identical; total edit distance 1 over 323 characters (greedy vs beam search).

Licence: BSD-3-Clause; ported files are Apache-2.0 (see NOTICE).
