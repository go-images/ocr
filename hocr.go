// Copyright 2026 The go-ocr authors. BSD-3-Clause.

package ocr

import (
	"bufio"
	"fmt"
	"html"
	"image"
	"io"
)

// WriteHOCR writes the page as hOCR (the format of `tesseract ... hocr`): an
// ocr_page of ocr_carea blocks, one ocr_par and its ocr_line lines each, whose
// ocrx_word words carry bbox and x_wconf. Lines carry their baseline as
// "0 <offset>", the offset being from the bottom of the line's box.
func WriteHOCR(w io.Writer, p *Page) error {
	bw := bufio.NewWriter(w)
	fmt.Fprint(bw, `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">
 <head>
  <title></title>
  <meta http-equiv="Content-Type" content="text/html;charset=utf-8" />
  <meta name='ocr-system' content='go-images/ocr' />
  <meta name='ocr-capabilities' content='ocr_page ocr_carea ocr_par ocr_line ocrx_word' />
 </head>
 <body>
`)
	fmt.Fprintf(bw, "  <div class='ocr_page' id='page_1' title='bbox %d %d %d %d; ppageno 0'>\n",
		p.Bounds.Min.X, p.Bounds.Min.Y, p.Bounds.Max.X, p.Bounds.Max.Y)
	// Words are in reading order, so a block and a line are each a run.
	for i := 0; i < len(p.Words); {
		j := i
		for j < len(p.Words) && p.Words[j].Block == p.Words[i].Block {
			j++
		}
		block := p.Words[i:j]
		n := p.Words[i].Block + 1
		box := union(block)
		fmt.Fprintf(bw, "   <div class='ocr_carea' id='block_1_%d' title=\"%s\">\n", n, bbox(box))
		fmt.Fprintf(bw, "    <p class='ocr_par' id='par_1_%d' lang='eng' title=\"%s\">\n", n, bbox(box))
		for k := 0; k < len(block); {
			m := k
			for m < len(block) && block[m].Line == block[k].Line {
				m++
			}
			line := block[k:m]
			lb := union(line)
			fmt.Fprintf(bw, "     <span class='ocr_line' id='line_1_%d' title=\"%s; baseline 0 %d\">", line[0].Line+1, bbox(lb), line[0].Baseline-lb.Max.Y)
			for q, wd := range line {
				fmt.Fprintf(bw, "<span class='ocrx_word' id='word_1_%d_%d' title='%s; x_wconf %d'>%s</span>",
					line[0].Line+1, q+1, bbox(wd.Box), wd.Conf, html.EscapeString(CleanText(wd.Text)))
				if q < len(line)-1 {
					bw.WriteByte(' ')
				}
			}
			fmt.Fprint(bw, "</span>\n")
			k = m
		}
		fmt.Fprint(bw, "    </p>\n   </div>\n")
		i = j
	}
	fmt.Fprint(bw, "  </div>\n </body>\n</html>\n")
	return bw.Flush()
}

func bbox(r image.Rectangle) string {
	return fmt.Sprintf("bbox %d %d %d %d", r.Min.X, r.Min.Y, r.Max.X, r.Max.Y)
}

func union(ws []Word) image.Rectangle {
	r := ws[0].Box
	for _, w := range ws[1:] {
		r = r.Union(w.Box)
	}
	return r
}
