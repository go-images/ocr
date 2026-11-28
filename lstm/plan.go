// Copyright 2026 The go-ocr authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

package lstm

import (
	"fmt"

	"github.com/go-images/ocr/traineddata"
)

// The budget of one run. Forward and New refuse (ErrTooLarge) a network and an
// image whose planned cost exceeds either figure, before allocating anything.
const (
	// MaxWork bounds the multiply-accumulates of one run: about a minute of
	// one core. A tessdata_best line at MaxImageWidth costs under a tenth of it.
	MaxWork = 1 << 37
	// MaxTotalElems bounds the elements of all the tensors a run produces, summed
	// (a parallel layer keeps every child's output next to their concatenation).
	MaxTotalElems = 1 << 29
)

// extent is the shape of a tensor.
type extent struct{ h, w, d int }

// cost is what a plan has used so far.
type cost struct {
	work, elems int64
	// maxWork and maxElems are the budget; zero means MaxWork and MaxTotalElems.
	maxWork, maxElems int64
}

// Limits is the budget of one run. A zero field means the default (MaxWork,
// MaxTotalElems); a negative one is refused by NewWithLimits.
type Limits struct {
	MaxWork       int64
	MaxTotalElems int64
}

func (c *cost) budget() (work, elems int64) {
	work, elems = c.maxWork, c.maxElems
	if work == 0 {
		work = MaxWork
	}
	if elems == 0 {
		elems = MaxTotalElems
	}
	return work, elems
}

// spend adds work and the elements of a tensor produced, refusing the plan
// that leaves either budget. Each term is under 2^60 (a checked shape times a
// matrix width) and the sums stay under the budget, so nothing wraps.
func (c *cost) spend(work, elems int64) error {
	c.work += work
	c.elems += elems
	bw, be := c.budget()
	if c.work > bw || c.elems > be {
		return fmt.Errorf("%w: cost %d operations and %d elements, budget %d and %d", ErrTooLarge, c.work, c.elems, bw, be)
	}
	return nil
}

// planner is implemented by every layer build returns: it gives the shape the
// layer produces from a shape, and spends what producing it costs.
type planner interface {
	plan(in extent, c *cost) (extent, error)
}

func planOf(l layer, in extent, c *cost) (extent, error) {
	switch p := l.(type) {
	case planner:
		return p.plan(in, c)
	}
	return extent{}, fmt.Errorf("%w: %T has no plan", ErrUnsupported, l)
}

// product is a*b*c as an int64, for a shape already under MaxTensorElems.
func product(a, b, c int) int64 { return int64(a) * int64(b) * int64(c) }

// mul is a*b saturating at 2^62: a work figure that large is refused anyway,
// and a wrapped one would not be.
func mul(a, b int64) int64 {
	if a != 0 && b > (1<<62)/a {
		return 1 << 62
	}
	return a * b
}

// out checks the shape h x w x d (d may be a product of int32-sized factors,
// so it is an int64 here) and charges the tensor and the work.
func (c *cost) out(h, w int, d, work int64) (extent, error) {
	if d > MaxTensorElems {
		return extent{}, fmt.Errorf("%w: %dx%dx%d", ErrTooLarge, h, w, d)
	}
	if err := checkShape(h, w, int(d)); err != nil {
		return extent{}, err
	}
	return extent{h, w, int(d)}, c.spend(work, product(h, w, int(d)))
}

func wantDepth(layer string, in extent, ni int) error {
	if in.d != ni {
		return fmt.Errorf("%w: %s input depth %d, want %d", ErrShape, layer, in.d, ni)
	}
	return nil
}

func (identityL) plan(in extent, _ *cost) (extent, error) { return in, nil }

func (s seriesL) plan(in extent, c *cost) (extent, error) {
	var err error
	for _, l := range s {
		if in, err = planOf(l, in, c); err != nil {
			return extent{}, err
		}
	}
	return in, nil
}

func (p parallelL) plan(in extent, c *cost) (extent, error) {
	var first extent
	d := int64(0)
	for k, l := range p {
		o, err := planOf(l, in, c)
		if err != nil {
			return extent{}, err
		}
		if k == 0 {
			first = o
		} else if o.h != first.h || o.w != first.w {
			return extent{}, fmt.Errorf("%w: parallel outputs %dx%d and %dx%d", ErrShape, first.h, first.w, o.h, o.w)
		}
		d += int64(o.d)
	}
	return c.out(first.h, first.w, d, 0)
}

func (r *reversedL) plan(in extent, c *cost) (extent, error) {
	if r.kind != traineddata.NTXYTranspose {
		o, err := planOf(r.child, in, c)
		if err != nil {
			return extent{}, err
		}
		// Two reversed copies are made, and the child's output is one of them.
		return o, c.spend(0, product(in.h, in.w, in.d)+product(o.h, o.w, o.d))
	}
	o, err := planOf(r.child, extent{in.w, in.h, in.d}, c)
	if err != nil {
		return extent{}, err
	}
	return extent{o.w, o.h, o.d}, c.spend(0, product(in.h, in.w, in.d)+product(o.h, o.w, o.d))
}

func (l *convolveL) plan(in extent, c *cost) (extent, error) {
	if err := wantDepth("convolve", in, l.ni); err != nil {
		return extent{}, err
	}
	d := int64(l.ni) * int64(2*l.hy+1) * int64(2*l.hx+1)
	return c.out(in.h, in.w, d, mul(product(in.h, in.w, 1), d))
}

func (m *maxpoolL) plan(in extent, c *cost) (extent, error) {
	if err := wantDepth("maxpool", in, m.ni); err != nil {
		return extent{}, err
	}
	return c.out(in.h/m.ys, in.w/m.xs, int64(m.ni), product(in.h, in.w, m.ni))
}

func (r *reconfigL) plan(in extent, c *cost) (extent, error) {
	if err := wantDepth("reconfig", in, r.ni); err != nil {
		return extent{}, err
	}
	return c.out(in.h/r.ys, in.w/r.xs, int64(r.ni)*int64(r.xs)*int64(r.ys), product(in.h, in.w, r.ni))
}

func (l *fcL) plan(in extent, c *cost) (extent, error) {
	if err := wantDepth("fully connected", in, l.ni); err != nil {
		return extent{}, err
	}
	return c.out(in.h, in.w, int64(l.no), mul(product(in.h, in.w, l.no), int64(l.m.w.Cols)))
}

func (l *lstmL) plan(in extent, c *cost) (extent, error) {
	if err := wantDepth("lstm", in, l.ni); err != nil {
		return extent{}, err
	}
	ow := in.w
	if l.summary {
		ow = 1
	}
	// The input is converted to the gates' element type: one more copy of it,
	// charged here and judged by the out call below.
	c.elems += product(in.h, in.w, in.d)
	return c.out(in.h, ow, int64(l.ns), mul(mul(product(in.h, in.w, 1), int64(4)*int64(l.ns)), int64(l.ni)+int64(l.ns)+1))
}
