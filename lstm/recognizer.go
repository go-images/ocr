// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of LSTMRecognizer::RecognizeLine's input path, NetworkIO::
// ComputeBlackWhite / Copy2DImage (src/lstm/networkio.cpp), STATS::ile
// (src/ccstruct/statistc.cpp) and LSTMRecognizer::DecodeLabel,
// (C) Google Inc., Apache-2.0.

package lstm

import (
	"fmt"
	"image"
	"image/color"
	"strings"
	"sync"

	"github.com/go-images/ocr/traineddata"
)

// Limits on the input image.
const (
	MaxImageWidth  = 1 << 16
	MaxImageHeight = 1 << 14
)

// Recognizer runs one model. It is safe for concurrent use.
type Recognizer struct {
	model  *traineddata.Model
	net    layer
	limits Limits

	beamOnce sync.Once
	beam     *beamTables
}

// New prepares a model for recognition with the default budget; see
// NewWithLimits.
func New(m *traineddata.Model) (*Recognizer, error) { return NewWithLimits(m, Limits{}) }

// NewWithLimits prepares a model for recognition, refusing networks with
// layers the runner does not execute (ErrUnsupported). The network must start
// with an Input layer of depth 1 (grey) and end in a single-row softmax. The
// run budget is lim (zero fields keep MaxWork and MaxTotalElems).
func NewWithLimits(m *traineddata.Model, lim Limits) (*Recognizer, error) {
	if lim.MaxWork < 0 || lim.MaxTotalElems < 0 {
		return nil, fmt.Errorf("%w: negative limits %+v", ErrUnsupported, lim)
	}
	if m == nil || m.Net == nil {
		return nil, fmt.Errorf("%w: nil model", ErrUnsupported)
	}
	net, err := build(m.Net)
	if err != nil {
		return nil, err
	}
	first := m.Net
	for first.Type.IsPlumbing() && len(first.Children) > 0 {
		first = first.Children[0]
	}
	if first.Type != traineddata.NTInput {
		return nil, fmt.Errorf("%w: network does not start with an Input layer", ErrUnsupported)
	}
	if first.Shape.Depth != 1 {
		return nil, fmt.Errorf("%w: input depth %d (only grey is supported)", ErrUnsupported, first.Shape.Depth)
	}
	if first.Shape.Height <= 0 || first.Shape.Height > MaxImageHeight {
		return nil, fmt.Errorf("%w: input height %d", ErrUnsupported, first.Shape.Height)
	}
	r := &Recognizer{model: m, net: net, limits: lim}
	// The heaviest line the limits allow must fit the budget, so that a
	// recogniser that exists can run any image Forward admits.
	height := int(first.Shape.Height)
	if err := r.check(height, min(MaxImageWidth, MaxTensorElems/height)); err != nil {
		return nil, err
	}
	return r, nil
}

// check plans a run on an h x w grey image: every layer's shape must agree
// with the next, the output must have the model's Net.No classes, and the
// cost must fit MaxWork and MaxTotalElems.
func (r *Recognizer) check(h, w int) error {
	if err := checkShape(h, w, 1); err != nil {
		return err
	}
	out, err := planOf(r.net, extent{h, w, 1}, &cost{maxWork: r.limits.MaxWork, maxElems: r.limits.MaxTotalElems})
	if err != nil {
		return err
	}
	if out.d != r.model.Net.No {
		return fmt.Errorf("%w: the layers end in %d outputs, the model says %d", ErrShape, out.d, r.model.Net.No)
	}
	return nil
}

// InputHeight is the line height the network expects.
func (r *Recognizer) InputHeight() int {
	n := r.model.Net
	for n.Type.IsPlumbing() && len(n.Children) > 0 {
		n = n.Children[0]
	}
	return int(n.Shape.Height)
}

// Output is the network output: Steps rows of Classes probabilities.
type Output struct {
	Steps, Classes int
	// P holds Steps*Classes float32 probabilities, row-major.
	P []float32
}

// Row returns the probabilities of time step t.
func (o *Output) Row(t int) []float32 { return o.P[t*o.Classes : (t+1)*o.Classes] }

// Forward runs the network on a grey line image whose height equals
// InputHeight (use ScaleToHeight otherwise).
func (r *Recognizer) Forward(img *image.Gray) (*Output, error) {
	b := img.Bounds()
	h, w := b.Dy(), b.Dx()
	if w <= 0 || h <= 0 || w > MaxImageWidth || h > MaxImageHeight {
		return nil, fmt.Errorf("%w: %dx%d", ErrImage, w, h)
	}
	if h != r.InputHeight() {
		return nil, fmt.Errorf("%w: height %d, the network wants %d", ErrImage, h, r.InputHeight())
	}
	// Shapes and cost are worked out before the first allocation.
	if err := r.check(h, w); err != nil {
		return nil, err
	}
	in := alloc(h, w, 1, false)
	black, contrast := computeBlackWhite(img)
	for y := 0; y < h; y++ {
		row := img.Pix[y*img.Stride : y*img.Stride+w]
		for x, p := range row {
			in.f[y*w+x] = (float32(p)-black)/contrast - 1
		}
	}
	rng := &tRand{}
	rng.seed = uint64(int64(r.model.SampleIteration) * 0x10000001)
	rng.intRand()
	out, err := r.net.forward(in, rng)
	if err != nil {
		return nil, err
	}
	if out.h != 1 {
		return nil, fmt.Errorf("%w: output height %d, want 1", ErrShape, out.h)
	}
	out = out.toFloat()
	return &Output{Steps: out.w, Classes: out.d, P: out.f}, nil
}

// Recognize reads one text line, scaling it to the network height first, and
// decodes with a greedy CTC pass (no dictionary, no beam search).
func (r *Recognizer) Recognize(img image.Image) (string, error) {
	o, err := r.forwardLine(img, 0)
	if err != nil {
		return "", err
	}
	return r.Decode(o), nil
}

// RecognizeBeam is Recognize with the recoding beam search of [Recognizer.DecodeBeam]
// in place of the greedy pass, and returns the characters with their
// certainties and time-step extents.
func (r *Recognizer) RecognizeBeam(img image.Image) (*Line, error) {
	o, err := r.forwardLine(img, DefaultMaxBeamSteps)
	if err != nil {
		return nil, err
	}
	return r.DecodeBeam(o, 0)
}

// ForwardLine scales a line to the network height and runs the network.
func (r *Recognizer) ForwardLine(img image.Image) (*Output, error) { return r.forwardLine(img, 0) }

// ForwardLineMax is [Recognizer.ForwardLine] that refuses (ErrBeam) a line whose
// output would have more than maxSteps time steps (zero means
// [DefaultMaxBeamSteps]), BEFORE the line is scaled and the network run: the
// step count is planned from the shape alone, so a line the beam search would
// refuse afterwards does not first cost a forward pass.
func (r *Recognizer) ForwardLineMax(img image.Image, maxSteps int) (*Output, error) {
	if maxSteps <= 0 {
		maxSteps = DefaultMaxBeamSteps
	}
	return r.forwardLine(img, maxSteps)
}

// forwardLine scales a line and runs the network. A positive maxSteps is the
// step cap checked before anything is allocated.
func (r *Recognizer) forwardLine(img image.Image, maxSteps int) (*Output, error) {
	// The scaled width is known from the bounds alone, and is refused before
	// anything is allocated: a W x 1 line scaled to 36 rows is 36*W bytes.
	b := img.Bounds()
	dw := b.Dx()
	if b.Dy() != r.InputHeight() && b.Dx() > 0 && b.Dy() > 0 {
		if dw = scaledWidth(b.Dx(), b.Dy(), r.InputHeight()); dw > MaxImageWidth {
			return nil, fmt.Errorf("%w: %dx%d scaled to height %d is %d wide, over %d", ErrImage, b.Dx(), b.Dy(), r.InputHeight(), dw, MaxImageWidth)
		}
	}
	if maxSteps > 0 && dw > 0 && dw <= MaxImageWidth {
		// A plan that fails is left for Forward to report in its own words.
		if out, err := planOf(r.net, extent{r.InputHeight(), dw, 1}, &cost{maxWork: r.limits.MaxWork, maxElems: r.limits.MaxTotalElems}); err == nil && out.w > maxSteps {
			return nil, fmt.Errorf("%w: %d steps exceed %d", ErrBeam, out.w, maxSteps)
		}
	}
	g := ToGray(img)
	if g.Bounds().Dy() != r.InputHeight() {
		g = ScaleToHeight(g, r.InputHeight())
	}
	return r.Forward(g)
}

// ToGray converts any image to 8-bit grey with a zero-origin rectangle.
func ToGray(img image.Image) *image.Gray {
	b := img.Bounds()
	if g, ok := img.(*image.Gray); ok && b.Min == (image.Point{}) {
		return g
	}
	g := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			g.SetGray(x, y, color.GrayModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.Gray))
		}
	}
	return g
}

// histogram is the 256-bin STATS of the C++ source.
type histogram struct {
	buckets [256]int32
	total   int64
}

func (h *histogram) add(v int) { h.buckets[v]++; h.total++ }

// ile is STATS::ile for rangemin 0, rangemax 256 (statistc.cpp).
func (h *histogram) ile(frac float32) float32 {
	// An empty histogram needs no case of its own: target clamps to 0, the loop
	// does not run and index stays 0.
	target := frac * float32(h.total)
	if target < 1 {
		target = 1
	}
	if target > float32(h.total) {
		target = float32(h.total)
	}
	var sum int32
	index := 0
	for index <= 255 && float32(sum) < target {
		sum += h.buckets[index]
		index++
	}
	if index > 0 {
		return float32(index) - (float32(sum)-target)/float32(h.buckets[index-1])
	}
	return 0
}

// computeBlackWhite is NetworkIO::ComputeBlackWhite: it scans the middle row
// for local minima and maxima, and takes the 25th percentile of the minima and
// the 75th of the maxima.
func computeBlackWhite(img *image.Gray) (black, contrast float32) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	var mins, maxes histogram
	if w >= 3 {
		row := img.Pix[(h/2)*img.Stride : (h/2)*img.Stride+w]
		prev, curr, next := int(row[0]), int(row[1]), 0
		for x := 1; x < w-1; x++ {
			next = int(row[x+1])
			if (curr < prev && curr <= next) || (curr <= prev && curr < next) {
				mins.add(curr)
			}
			if (curr > prev && curr >= next) || (curr >= prev && curr > next) {
				maxes.add(curr)
			}
			prev, curr = curr, next
		}
	}
	black, white := float32(0), float32(255)
	if mins.total > 0 {
		black = mins.ile(0.25)
	}
	if maxes.total > 0 {
		white = maxes.ile(0.75)
	}
	contrast = (white - black) / 2
	if contrast <= 0 {
		contrast = 1
	}
	return black, contrast
}

// Decode is a greedy CTC decode: the best label of each step, repeats
// collapsed, blanks dropped, then the recoder turns label runs into
// characters. It is not Tesseract's RecodeBeamSearch (phase 2).
func (r *Recognizer) Decode(o *Output) string {
	var sb strings.Builder
	for _, s := range r.DecodeSymbols(o) {
		sb.WriteString(s.Text)
	}
	return sb.String()
}

// Symbol is one decoded character with its confidence: the largest
// probability reached by its label over the run of steps that emitted it (the
// smallest such value when the character is a sequence of labels).
type Symbol struct {
	Text string
	Conf float32
}

// DecodeSymbols is Decode with a confidence per character.
func (r *Recognizer) DecodeSymbols(o *Output) []Symbol {
	m := r.model
	var labels []int32
	var probs []float32
	prev := -1
	for t := 0; t < o.Steps; t++ {
		row := o.Row(t)
		best := 0
		for c, p := range row {
			if p > row[best] {
				best = c
			}
		}
		if best != m.NullChar {
			if best != prev {
				labels = append(labels, int32(best))
				probs = append(probs, row[best])
			} else if row[best] > probs[len(probs)-1] {
				probs[len(probs)-1] = row[best]
			}
		}
		prev = best
	}
	var syms []Symbol
	var code []int32
	conf := float32(1)
	for i, l := range labels {
		code = append(code, l)
		conf = min(conf, probs[i])
		id := m.Recoder.Decode(code)
		if id >= 0 && (i+1 == len(labels) || len(code) == traineddata.MaxCodeLen || m.Recoder.IsValidFirstCode(labels[i+1])) {
			syms = append(syms, Symbol{Text: m.Unicharset.Normed[id], Conf: conf})
			code, conf = code[:0], 1
		} else if len(code) >= traineddata.MaxCodeLen {
			code, conf = code[:0], 1
		}
	}
	return syms
}

// scaledWidth is the width of an sw x sh image scaled to the given height,
// at least 1.
func scaledWidth(sw, sh, height int) int {
	// Compared as a float64 before the conversion: on a 32-bit int an extreme
	// width would be out of range. Anything past MaxImageWidth is saturated
	// there, which every caller refuses anyway.
	f := float64(sw)*float64(height)/float64(sh) + 0.5
	if f >= float64(MaxImageWidth+1) {
		return MaxImageWidth + 1
	}
	return max(1, int(f))
}

// ScaleToHeight resizes a grey image to the given height keeping the aspect
// ratio: area averaging when shrinking, bilinear when enlarging. It is not
// bit-identical to leptonica's pixScale, which Tesseract uses. The result is
// height*width bytes whatever the source: a caller bounds scaledWidth first, as
// Recognize does.
func ScaleToHeight(g *image.Gray, height int) *image.Gray {
	b := g.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sh == height || sh == 0 || sw == 0 {
		return g
	}
	dw := scaledWidth(sw, sh, height)
	out := image.NewGray(image.Rect(0, 0, dw, height))
	fx, fy := float64(sw)/float64(dw), float64(sh)/float64(height)
	at := func(x, y int) float64 { return float64(g.Pix[y*g.Stride+x]) }
	for y := 0; y < height; y++ {
		for x := 0; x < dw; x++ {
			var v float64
			if fx >= 1 && fy >= 1 {
				x0, x1 := float64(x)*fx, float64(x+1)*fx
				y0, y1 := float64(y)*fy, float64(y+1)*fy
				var sum, wsum float64
				for yy := int(y0); yy < sh && float64(yy) < y1; yy++ {
					wy := min(y1, float64(yy+1)) - max(y0, float64(yy))
					for xx := int(x0); xx < sw && float64(xx) < x1; xx++ {
						wx := min(x1, float64(xx+1)) - max(x0, float64(xx))
						sum += at(xx, yy) * wx * wy
						wsum += wx * wy
					}
				}
				v = sum / wsum
			} else {
				sx, sy := (float64(x)+0.5)*fx-0.5, (float64(y)+0.5)*fy-0.5
				sx, sy = min(max(sx, 0), float64(sw-1)), min(max(sy, 0), float64(sh-1))
				x0, y0 := int(sx), int(sy)
				x1, y1 := min(x0+1, sw-1), min(y0+1, sh-1)
				ax, ay := sx-float64(x0), sy-float64(y0)
				v = at(x0, y0)*(1-ax)*(1-ay) + at(x1, y0)*ax*(1-ay) + at(x0, y1)*(1-ax)*ay + at(x1, y1)*ax*ay
			}
			out.Pix[y*out.Stride+x] = uint8(v + 0.5)
		}
	}
	return out
}
