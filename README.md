# go-images/ocr

Pure-Go (CGO=0) reader for Tesseract LSTM models. Phase 1: parse a
`.traineddata` file (int8 "fast" or float "best") and recognise one line of
text with greedy CTC decoding (the equivalent of `--psm 7` without beam
search or dictionary).

- `traineddata`: container, unicharset, recoder and network parser (bounded,
  fuzzed).
- `lstm`: Input, Convolve, Maxpool, Reconfig, LSTM, FullyConnected, Softmax.
- `cmd/ocrline`: `ocrline [--model eng.traineddata] line.png`.

Oracle (tesseract 5.5.4, tessdata_fast eng 4.1.0): 9 of 10 recorded lines are
identical; total edit distance 1 over 323 characters (greedy vs beam search).

Not yet: beam search, layout analysis, PDF text layer. The full README,
landing and docs follow the first release. Licence: BSD-3-Clause; ported files
are Apache-2.0 (see NOTICE).
