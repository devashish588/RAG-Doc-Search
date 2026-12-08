"""Conservative native PDF math reconstruction from characters and ruled bars.

Raw text remains in the extraction manifest. No exercise answers are inferred.
Unknown/private glyphs remain visible and are reported for visual review.
"""
import re
import unicodedata

import pymupdf


def _unknown(value):
    return value == "\ufffd" or unicodedata.category(value) == "Co"


def _compose(group):
    text, raised = '', ''
    for char in group:
        if char['superscript'] and char['text'].strip():
            raised += char['text']
        else:
            if raised:
                text += '^('+raised+')'
                raised = ''
            text += char['text']
    return text+('^('+raised+')' if raised else '')


class PageLayout:
    def __init__(self, page):
        self.page = page
        self.chars = []
        trace = {(round(c[2][0], 1), round(c[2][1], 1)): chr(c[0])
                 for span in page.get_texttrace() for c in span['chars']
                 if 0 < c[0] <= 0x10ffff}
        flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        for bi, block in enumerate(page.get_text('rawdict', flags=flags, sort=True)['blocks']):
            if block['type'] != 0:
                continue
            for li, line in enumerate(block['lines']):
                for span in line['spans']:
                    for char in span['chars']:
                        value = char['c']
                        replacement = trace.get(tuple(round(x, 1) for x in char['origin']))
                        if _unknown(value) and replacement and not _unknown(replacement):
                            value = replacement
                        self.chars.append(dict(text=value, bbox=char['bbox'], origin=char['origin'],
                                               size=span['size'], superscript=bool(span['flags'] & 1),
                                               block=bi, line=li))
        self.bars = []
        for drawing in page.get_drawings():
            for item in drawing['items']:
                if item[0] == 'l':
                    a, b = item[1:3]
                    if abs(a.y-b.y) < .6 and 3 <= abs(a.x-b.x) <= 200:
                        self.bars.append((min(a.x,b.x), (a.y+b.y)/2, max(a.x,b.x)))

    def text(self, clip=None, reconstruct_fractions=False):
        # Use glyph centres rather than clipping entire font boxes: adjacent
        # table rows can share ascenders/descenders across cell boundaries.
        rect = pymupdf.Rect(clip) if clip is not None else self.page.rect * self.page.derotation_matrix
        chars = [c for c in self.chars if rect.contains(pymupdf.Point(
            (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2))]
        consumed, fractions = set(), []
        # A ruled line is not typed math. Only a caller holding a confirmed
        # table-cell boundary may request fraction reconstruction. Unstructured
        # pages/figures keep native layout for the subsequent vision route.
        for x0, y, x1 in (self.bars if reconstruct_fractions and clip is not None else []):
            if not (rect.x0+1 < x0 < x1 < rect.x1-1 and rect.y0+2 < y < rect.y1-2):
                continue
            if not rect.contains(pymupdf.Point((x0+x1)/2,y)):
                continue
            candidates = [(i,c) for i,c in enumerate(chars) if i not in consumed and
                          x0-1.5 <= (c['bbox'][0]+c['bbox'][2])/2 <= x1+1.5 and c['text'].strip()]
            above = [(i,c) for i,c in candidates if 0 < y-c['origin'][1] < c['size']*1.4]
            below = [(i,c) for i,c in candidates if 0 < c['origin'][1]-y < c['size']*1.7]
            if not above or not below:
                continue
            ay = max(c['origin'][1] for _,c in above)
            by = min(c['origin'][1] for _,c in below)
            if any(c['superscript'] and (0 < ay-c['origin'][1] < c['size']*2 or
                                        0 < by-c['origin'][1] < c['size']*2)
                   for _,c in candidates):
                continue
            above = [(i,c) for i,c in above if abs(c['origin'][1]-ay) < 2]
            below = [(i,c) for i,c in below if abs(c['origin'][1]-by) < 2]
            def contiguous_and_centered(items):
                ordered=sorted((c for _,c in items),key=lambda c:c['bbox'][0])
                centre=(ordered[0]['bbox'][0]+ordered[-1]['bbox'][2])/2
                if abs(centre-(x0+x1)/2)>max(2,(x1-x0)*.18):
                    return False
                return all(right['bbox'][0]-left['bbox'][2] <= max(left['size'],right['size'])*.6
                           for left,right in zip(ordered,ordered[1:]))
            if not contiguous_and_centered(above) or not contiguous_and_centered(below):
                continue
            width = max(c['bbox'][2] for _,c in above+below)-min(c['bbox'][0] for _,c in above+below)
            # A table rule/underline is not a fraction bar. Require a tight
            # mathematical numerator and denominator centred on the rule.
            if width < (x1-x0)*.55 or width > (x1-x0)+5:
                continue
            numerator = ''.join(c['text'] for _,c in sorted(above,key=lambda v:v[1]['bbox'][0])).strip()
            denominator = ''.join(c['text'] for _,c in sorted(below,key=lambda v:v[1]['bbox'][0])).strip()
            if not all(re.fullmatch(r'[\dA-Za-z+\-−().]+',v) and
                       not re.search(r'[A-Za-z]{2,}',v) for v in (numerator,denominator)):
                continue
            def term(value):
                return value if re.fullmatch(r'[\w]+',value) else '('+value+')'
            fractions.append(dict(text=term(numerator)+'/'+term(denominator), bbox=(x0,y-12,x1,y+12),
                                  origin=(x0,y), size=12, superscript=False,
                                  block=above[0][1]['block'], line=above[0][1]['line']))
            consumed.update(i for i,_ in above+below)
        remaining = [c for i,c in enumerate(chars) if i not in consumed]+fractions
        # A compact cell containing adjacent fractions is one math expression.
        # PDF block order often lists all numerators before the multiplication
        # signs. Use horizontal geometry only within this bounded math band.
        if clip is not None and fractions and remaining and (
            max(c['bbox'][3] for c in remaining)-min(c['bbox'][1] for c in remaining)
            <= max(c['size'] for c in remaining)*3):
            return _compose(sorted(remaining,key=lambda c:c['bbox'][0])).strip()
        groups = {}
        for char in remaining:
            groups.setdefault((char['block'],char['line']),[]).append(char)
        lines = []
        previous_block=None
        for key, group in sorted(groups.items()):
            group.sort(key=lambda c:c['bbox'][0])
            text = _compose(group)
            if text.strip():
                if clip is None and previous_block is not None and key[0]!=previous_block:
                    lines.append('')
                lines.append(text.strip())
                previous_block=key[0]
        return '\n'.join(lines)

    def lines(self):
        """Whole-page text plus each line's bbox and offset range, for
        mapping a later chunk's character span back to a page region.
        Mirrors text()'s clip=None grouping exactly, so offsets line up
        with what text() returns for the same page."""
        rect = self.page.rect * self.page.derotation_matrix
        chars = [c for c in self.chars if rect.contains(pymupdf.Point(
            (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2))]
        groups = {}
        for char in chars:
            groups.setdefault((char['block'], char['line']), []).append(char)
        pieces = []
        previous_block = None
        for key, group in sorted(groups.items()):
            group.sort(key=lambda c: c['bbox'][0])
            text = _compose(group)
            if not text.strip():
                continue
            if previous_block is not None and key[0] != previous_block:
                pieces.append(('', None))
            bbox = (min(c['bbox'][0] for c in group), min(c['bbox'][1] for c in group),
                    max(c['bbox'][2] for c in group), max(c['bbox'][3] for c in group))
            pieces.append((text.strip(), bbox))
            previous_block = key[0]
        parts, records, offset = [], [], 0
        for piece_text, bbox in pieces:
            if parts:
                parts.append('\n')
                offset += 1
            parts.append(piece_text)
            if bbox is not None:
                records.append(dict(start=offset, end=offset+len(piece_text), bbox=list(bbox)))
            offset += len(piece_text)
        return ''.join(parts), records

    def warnings(self, text):
        return sorted(set(c for c in text if _unknown(c)))
