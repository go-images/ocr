// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Port of RecodeBeamSearch without a dictionary (src/lstm/recodebeam.cpp,
// recodebeam.h), GenericHeap (src/ccutil/genericheap.h), the decoding tables of
// UnicharCompress::SetupDecoder (src/ccutil/unicharcompress.cpp) and
// NetworkIO::ProbToCertainty (src/lstm/networkio.cpp), (C) Google Inc.,
// Apache-2.0. The constants kDictRatio and kCertOffset are those of
// src/lstm/lstmrecognizer.cpp.
//
// What is ported: the non-dawg beams (the lattice that tesseract builds when
// the language has no dictionary, or when it is switched off) and the
// extraction of the best path with ExtractPathAsUnicharIds. What is not: the
// dawg beams (so no dictionary, no word list, no punctuation DAWG), the second
// best path, the whitelist/blacklist, and the "simple text" mode of models
// trained with a softmax loss (those have no recoder to search). The heap, the
// order in which the beams are visited and the arithmetic (float32 scores) are
// followed line for line, because the result of a beam search depends on the
// order in which ties are met.

package lstm

import (
	"errors"
	"fmt"
	"math"

	"github.com/go-images/ocr/traineddata"
)

// Beam search constants, from tesseract.
const (
	// beamTopN is kBeamWidths[0]: how many outputs of a step are examined.
	beamTopN = 5
	// beamMinCertainty is RecodeBeamSearch::kMinCertainty.
	beamMinCertainty = float32(-20)
	// beamDictRatio is kDictRatio: certainties are multiplied by it when no
	// dictionary is used.
	beamDictRatio = float32(2.25)
	// beamCertOffset is kCertOffset.
	beamCertOffset = -0.085
	// DefaultMaxBeamSteps bounds the length of a line, in network time steps.
	// The live lattice holds at most about 480 nodes per step.
	DefaultMaxBeamSteps = 1 << 13
)

// beamWidths is kBeamWidths: the width of the beam at each code length.
var beamWidths = [traineddata.MaxCodeLen + 1]int{5, 10, 16, 16, 16, 16, 16, 16, 16, 16}

// ErrBeam reports a network output the beam search cannot decode.
var ErrBeam = errors.New("lstm: cannot beam-decode this output")

// node continuations, as NodeContinuation.
const (
	ncAnything = iota
	ncOnlyDup
	ncNoDup
	ncCount
)

// top-n states, as TopNState.
const (
	tnTop2 = iota
	tnTopN
	tnAlsoRan
	tnCount
)

const (
	numLengths = traineddata.MaxCodeLen + 1
	numBeams   = ncCount * numLengths // no dawg beams: BeamIndex(false, cont, len)
	unicharSp  = 0                    // UNICHAR_SPACE
	invalidID  = -1
)

func beamIndex(cont, length int) int { return cont*numLengths + length }

// node is a RecodeNode: one position of a path through the lattice.
type node struct {
	code  int32
	uniID int
	dup   bool
	cert  float32 // certainty of this position alone
	score float32 // certainty of the path up to here
	prev  *node
	hash  uint64
}

// minHeap is GenericHeap with the smallest element on top. The sifting is the
// same as genericheap.h, so equal keys land where tesseract puts them.
type minHeap[T any] struct {
	a    []T
	less func(x, y T) bool
}

func (h *minHeap[T]) size() int { return len(h.a) }

func (h *minHeap[T]) siftUp(hole int, p T) int {
	for hole > 0 {
		parent := (hole+1)/2 - 1
		if !h.less(p, h.a[parent]) {
			break
		}
		h.a[hole] = h.a[parent]
		hole = parent
	}
	return hole
}

func (h *minHeap[T]) siftDown(hole int, p T) int {
	n := len(h.a)
	for {
		child := hole*2 + 1
		if child >= n {
			break
		}
		if child+1 < n && h.less(h.a[child+1], h.a[child]) {
			child++
		}
		if !h.less(h.a[child], p) {
			break
		}
		h.a[hole] = h.a[child]
		hole = child
	}
	return hole
}

func (h *minHeap[T]) push(p T) {
	h.a = append(h.a, p)
	hole := h.siftUp(len(h.a)-1, p)
	h.a[hole] = p
}

// pop removes and returns the top. The heap must not be empty.
func (h *minHeap[T]) pop() T {
	top := h.a[0]
	n := len(h.a) - 1
	if n > 0 {
		hole := h.a[n]
		h.a = h.a[:n]
		i := h.siftDown(0, hole)
		h.a[i] = hole
	} else {
		h.a = h.a[:n]
	}
	return top
}

func (h *minHeap[T]) reshuffle(index int) {
	hole := h.a[index]
	i := h.siftDown(index, hole)
	i = h.siftUp(i, hole)
	h.a[i] = hole
}

// codeKey is a recoded prefix as a map key.
type codeKey struct {
	n int
	v [traineddata.MaxCodeLen]int32
}

// beamTables are UnicharCompress's final_codes_ and next_codes_.
type beamTables struct {
	final, next map[codeKey][]int32
}

func newBeamTables(rc *traineddata.Recoder) *beamTables {
	t := &beamTables{final: map[codeKey][]int32{}, next: map[codeKey][]int32{}}
	contains := func(l []int32, v int32) bool {
		for _, x := range l {
			if x == v {
				return true
			}
		}
		return false
	}
	for _, code := range rc.Encoder {
		if code.Len == 0 {
			continue
		}
		l := code.Len - 1
		prefix := codeKey{n: l, v: code.V}
		for i := l; i < len(prefix.v); i++ { // Truncate: later entries are zero
			prefix.v[i] = 0
		}
		if fl, ok := t.final[prefix]; !ok {
			t.final[prefix] = []int32{code.V[l]}
			for l > 0 {
				l--
				p := codeKey{n: l, v: code.V}
				for i := l; i < len(p.v); i++ {
					p.v[i] = 0
				}
				if nl, ok := t.next[p]; !ok {
					t.next[p] = []int32{code.V[l]}
				} else {
					if !contains(nl, code.V[l]) {
						t.next[p] = append(nl, code.V[l])
					}
					break
				}
			}
		} else if !contains(fl, code.V[l]) {
			t.final[prefix] = append(fl, code.V[l])
		}
	}
	return t
}

// probToCertainty is NetworkIO::ProbToCertainty.
var minProb = float32(math.Exp(float64(beamMinCertainty)))

func probToCertainty(p float32) float32 {
	if p > minProb {
		return float32(math.Log(float64(p)))
	}
	return beamMinCertainty
}

// beamStep is a RecodeBeam: the heaps of one time step.
type beamStep struct {
	beams [numBeams]minHeap[*node]
}

func nodeLess(a, b *node) bool { return a.score < b.score }

func newBeamStep() *beamStep {
	s := &beamStep{}
	for i := range s.beams {
		s.beams[i].less = nodeLess
	}
	return s
}

// beamSearch is one decoding. It is not shared between goroutines.
type beamSearch struct {
	rc       *traineddata.Recoder
	tables   *beamTables
	nullChar int
	out      *Output

	flags      []uint8
	topCode    int
	secondCode int
	topHeap    minHeap[topPair]
}

type topPair struct {
	key  float32
	data int
}

func (b *beamSearch) computeTopN(outputs []float32, topN int) {
	if cap(b.flags) < len(outputs) {
		b.flags = make([]uint8, len(outputs))
	}
	b.flags = b.flags[:len(outputs)]
	for i := range b.flags {
		b.flags[i] = tnAlsoRan
	}
	b.topCode, b.secondCode = -1, -1
	h := &b.topHeap
	h.a = h.a[:0]
	for i, o := range outputs {
		if h.size() < topN || o > h.a[0].key {
			h.push(topPair{o, i})
			if h.size() > topN {
				h.pop()
			}
		}
	}
	for h.size() > 0 {
		e := h.pop()
		if h.size() > 1 {
			b.flags[e.data] = tnTopN
		} else {
			b.flags[e.data] = tnTop2
			if h.size() == 0 {
				b.topCode = e.data
			} else {
				b.secondCode = e.data
			}
		}
	}
	b.flags[b.nullChar] = tnTop2
}

func (b *beamSearch) decodeStep(outputs []float32, t int, prevStep, step *beamStep) {
	if t == 0 {
		b.continueContext(nil, beamIndex(ncAnything, 0), outputs, tnTop2, step)
		return
	}
	total := 0
	for tn := 0; tn < tnCount && total == 0; tn++ {
		for index := 0; index < numBeams; index++ {
			h := &prevStep.beams[index]
			for i := h.size() - 1; i >= 0; i-- {
				b.continueContext(h.a[i], index, outputs, tn, step)
			}
		}
		for index := 0; index < numBeams; index++ {
			if index/numLengths == ncAnything {
				total += step.beams[index].size()
			}
		}
	}
}

// continueContext is RecodeBeamSearch::ContinueContext without dictionaries.
func (b *beamSearch) continueContext(prev *node, index int, outputs []float32, topN int, step *beamStep) {
	var prefix, full traineddata.Code
	length := index % numLengths
	prevCont := index / numLengths
	previous := prev
	for p := length - 1; p >= 0 && previous != nil; p-- {
		for previous.dup || int(previous.code) == b.nullChar {
			previous = previous.prev
			if previous == nil {
				break
			}
		}
		if previous == nil {
			return
		}
		prefix.V[p] = previous.code
		full.V[p] = previous.code
		previous = previous.prev
	}
	prefix.Len, full.Len = length, length

	null := b.nullChar
	if prev != nil {
		if int(b.flags[prev.code]) == topN {
			if prevCont != ncNoDup {
				cert := float32(float64(probToCertainty(outputs[prev.code])) + beamCertOffset)
				b.pushDupOrNoDawg(length, true, prev.code, prev.uniID, cert, ncAnything, prev, step)
			}
			if prevCont == ncAnything && topN == tnTop2 && int(prev.code) != null {
				cert := float32(float64(probToCertainty(outputs[prev.code]+outputs[null])) + beamCertOffset)
				b.pushDupOrNoDawg(length, true, prev.code, prev.uniID, cert, ncNoDup, prev, step)
			}
		}
		if prevCont == ncOnlyDup {
			return
		}
		if int(prev.code) != null && length > 0 && int(b.flags[null]) == topN {
			cert := float32(float64(probToCertainty(outputs[null])) + beamCertOffset)
			b.pushDupOrNoDawg(length, false, int32(null), invalidID, cert, ncAnything, prev, step)
		}
	}
	key := codeKey{n: length, v: prefix.V}
	for _, code := range b.tables.final[key] {
		if int(b.flags[code]) != topN {
			continue
		}
		if prev != nil && prev.code == code {
			continue
		}
		cert := float32(float64(probToCertainty(outputs[code])) + beamCertOffset)
		if cert < beamMinCertainty && int(code) != null {
			continue
		}
		full.V[length] = code
		full.Len = length + 1
		uniID := b.rc.Decode(full.V[:full.Len])
		if length == 0 && int(code) == null {
			uniID = invalidID
		}
		b.continueUnichar(code, uniID, cert, ncAnything, prev, step)
		if topN == tnTop2 && int(code) != null {
			prob := outputs[code] + outputs[null]
			if prev != nil && prevCont == ncAnything && int(prev.code) != null &&
				((int(prev.code) == b.topCode && int(code) == b.secondCode) ||
					(int(code) == b.topCode && int(prev.code) == b.secondCode)) {
				prob += outputs[prev.code]
			}
			cert = float32(float64(probToCertainty(prob)) + beamCertOffset)
			b.continueUnichar(code, uniID, cert, ncOnlyDup, prev, step)
		}
	}
	for _, code := range b.tables.next[key] {
		if int(b.flags[code]) != topN {
			continue
		}
		if prev != nil && prev.code == code {
			continue
		}
		cert := float32(float64(probToCertainty(outputs[code])) + beamCertOffset)
		b.pushDupOrNoDawg(length+1, false, code, invalidID, cert, ncAnything, prev, step)
		if topN == tnTop2 && int(code) != null {
			prob := outputs[code] + outputs[null]
			if prev != nil && prevCont == ncAnything && int(prev.code) != null &&
				((int(prev.code) == b.topCode && int(code) == b.secondCode) ||
					(int(code) == b.topCode && int(prev.code) == b.secondCode)) {
				prob += outputs[prev.code]
			}
			cert = float32(float64(probToCertainty(prob)) + beamCertOffset)
			b.pushDupOrNoDawg(length+1, false, code, invalidID, cert, ncOnlyDup, prev, step)
		}
	}
}

// continueUnichar is ContinueUnichar with use_dawgs == false and no dictionary.
func (b *beamSearch) continueUnichar(code int32, uniID int, cert float32, cont int, prev *node, step *beamStep) {
	b.pushHeapIfBetter(beamWidths[0], code, uniID, false, cert*beamDictRatio, prev, &step.beams[beamIndex(cont, 0)])
}

// pushDupOrNoDawg is PushDupOrNoDawgIfBetter with use_dawgs == false.
func (b *beamSearch) pushDupOrNoDawg(length int, dup bool, code int32, uniID int, cert float32, cont int, prev *node, step *beamStep) {
	cert *= beamDictRatio
	if cert >= beamMinCertainty || int(code) == b.nullChar {
		b.pushHeapIfBetter(beamWidths[length], code, uniID, dup, cert, prev, &step.beams[beamIndex(cont, length)])
	}
}

func (b *beamSearch) pushHeapIfBetter(maxSize int, code int32, uniID int, dup bool, cert float32, prev *node, h *minHeap[*node]) {
	score := cert
	if prev != nil {
		score += prev.score
	}
	if h.size() < maxSize || score > h.a[0].score {
		n := &node{code: code, uniID: uniID, dup: dup, cert: cert, score: score, prev: prev, hash: b.codeHash(code, dup, prev)}
		if b.updateHeapIfMatched(n, h) {
			return
		}
		h.push(n)
		if h.size() > maxSize {
			h.pop()
		}
	}
}

// updateHeapIfMatched is UpdateHeapIfMatched: the same code reached by the same
// sequence of codes is one hypothesis, and only the better score is kept.
func (b *beamSearch) updateHeapIfMatched(n *node, h *minHeap[*node]) bool {
	for i, e := range h.a {
		if e.code == n.code && e.hash == n.hash {
			if n.score > e.score {
				*e = *n
				h.reshuffle(i)
			}
			return true
		}
	}
	return false
}

// codeHash is ComputeCodeHash.
func (b *beamSearch) codeHash(code int32, dup bool, prev *node) uint64 {
	var hash uint64
	if prev != nil {
		hash = prev.hash
	}
	if !dup && int(code) != b.nullChar {
		num := uint64(b.rc.CodeRange)
		carry := ((hash >> 32) * num) >> 32
		hash *= num
		hash += carry
		hash += uint64(code)
	}
	return hash
}

// Char is one decoded character of a line.
type Char struct {
	ID   int    // unichar id
	Text string // its text (the normalised form, as in Decode)
	// Cert is its certainty: the natural log of its probability, scaled as
	// tesseract scales it, the worst of the steps that made it (and of the
	// blanks that preceded it). Zero is certain; below -20 is hopeless.
	Cert float32
	// X0 and X1 are the network time steps [X0, X1) the character occupies.
	// The steps between two characters are shared halfway.
	X0, X1 int
}

// Line is the best path of a beam search over one line.
type Line struct {
	Chars []Char
	// Steps is the number of network time steps.
	Steps int
}

// Text is the text of the line.
func (l *Line) Text() string {
	var s []byte
	for _, c := range l.Chars {
		s = append(s, c.Text...)
	}
	return string(s)
}

func (r *Recognizer) tables() *beamTables {
	r.beamOnce.Do(func() { r.beam = newBeamTables(r.model.Recoder) })
	return r.beam
}

// DecodeBeam decodes the network output with Tesseract's recoding beam search,
// without a dictionary: the lattice is kept, for every step, as 30 heaps of at
// most 5 to 16 hypotheses, and the best path of the last step is read back.
// Unlike the greedy [Recognizer.Decode], a character the network was unsure of
// can win over the locally best label when the labels around it agree.
//
// It refuses (ErrBeam) an output with more than maxSteps steps (zero means
// [DefaultMaxBeamSteps]), a class count that does not cover the recoder, or a
// probability that is not a finite number. No step is kept once the next is
// built, but the lattice is: its size is bounded by about 480 nodes per step.
func (r *Recognizer) DecodeBeam(o *Output, maxSteps int) (*Line, error) {
	if maxSteps <= 0 {
		maxSteps = DefaultMaxBeamSteps
	}
	m := r.model
	if o == nil || o.Steps < 0 || o.Classes <= 0 || len(o.P) != o.Steps*o.Classes {
		return nil, fmt.Errorf("%w: malformed output", ErrBeam)
	}
	if o.Steps > maxSteps {
		return nil, fmt.Errorf("%w: %d steps exceed %d", ErrBeam, o.Steps, maxSteps)
	}
	if o.Classes < m.Recoder.CodeRange || m.NullChar < 0 || m.NullChar >= o.Classes {
		return nil, fmt.Errorf("%w: %d classes, recoder range %d, null %d", ErrBeam, o.Classes, m.Recoder.CodeRange, m.NullChar)
	}
	for _, p := range o.P {
		if p != p || p < 0 || math.IsInf(float64(p), 0) {
			return nil, fmt.Errorf("%w: probability %v", ErrBeam, p)
		}
	}
	line := &Line{Steps: o.Steps}
	if o.Steps == 0 {
		return line, nil
	}
	b := &beamSearch{rc: m.Recoder, tables: r.tables(), nullChar: m.NullChar, out: o}
	b.topHeap.less = func(x, y topPair) bool { return x.key < y.key }
	var prev *beamStep
	for t := 0; t < o.Steps; t++ {
		row := o.Row(t)
		b.computeTopN(row, beamTopN)
		step := newBeamStep()
		b.decodeStep(row, t, prev, step)
		prev = step
	}
	path := b.bestPath(prev)
	b.extract(path, line)
	for i := range line.Chars {
		if id := line.Chars[i].ID; id >= 0 && id < len(m.Unicharset.Normed) {
			line.Chars[i].Text = m.Unicharset.Normed[id]
		}
	}
	return line, nil
}

// bestPath is ExtractBestPaths: the best-scoring node among the length-0 heaps
// of the continuations other than OnlyDup, the first met winning ties.
func (b *beamSearch) bestPath(last *beamStep) []*node {
	var best *node
	for c := 0; c < ncCount; c++ {
		if c == ncOnlyDup {
			continue
		}
		h := &last.beams[beamIndex(c, 0)]
		for _, n := range h.a {
			if best == nil || n.score > best.score {
				best = n
			}
		}
	}
	var path []*node
	for n := best; n != nil; n = n.prev {
		path = append(path, n)
	}
	for i, j := 0, len(path)-1; i < j; i, j = i+1, j-1 {
		path[i], path[j] = path[j], path[i]
	}
	return path
}

// extract is ExtractPathAsUnicharIds, with calculateCharBoundaries.
func (b *beamSearch) extract(nodes []*node, line *Line) {
	var starts, ends []int
	width := len(nodes)
	t := 0
	for t < width {
		certainty := float64(0)
		for t < width && nodes[t].uniID == invalidID {
			c := float64(nodes[t].cert)
			t++
			if c < certainty {
				certainty = c
			}
		}
		starts = append(starts, t)
		if t < width {
			id := nodes[t].uniID
			if id == unicharSp && len(line.Chars) > 0 {
				// All the certainty of the blanks before a space goes on the
				// character before it, except for the space itself.
				p := &line.Chars[len(line.Chars)-1]
				if c := float32(certainty); c < p.Cert {
					p.Cert = c
				}
				certainty = 0
			}
			line.Chars = append(line.Chars, Char{ID: id})
			for {
				c := float64(nodes[t].cert)
				t++
				if c < certainty {
					certainty = c
				}
				if !(t < width && nodes[t].dup) {
					break
				}
			}
			ends = append(ends, t)
			line.Chars[len(line.Chars)-1].Cert = float32(certainty)
		} else if len(line.Chars) > 0 {
			if c := float32(certainty); c < line.Chars[len(line.Chars)-1].Cert {
				line.Chars[len(line.Chars)-1].Cert = c
			}
		}
	}
	starts = append(starts, width)
	bounds := []int{0}
	for i := range ends {
		bounds = append(bounds, ends[i]+(starts[i+1]-ends[i])/2)
	}
	bounds = bounds[:len(bounds)-1]
	bounds = append(bounds, width)
	for i := range line.Chars {
		line.Chars[i].X0, line.Chars[i].X1 = bounds[i], bounds[i+1]
	}
}
