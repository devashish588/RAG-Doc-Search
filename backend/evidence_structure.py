"""Source geometry and contiguous text selection, independent of model answers.

These helpers preserve evidence roles. They never certify semantic entailment.
"""
import re


def text_spans(text):
    """Paragraph spans, with sentence boundaries for paragraphs over 700 chars."""
    spans = []
    for block in re.finditer(r'\S.*?(?=\n[ \t]*\n|\Z)', text, re.S):
        start, end = block.span()
        if end - start <= 700:
            spans.append((start, end))
            continue
        boundaries = [start]
        boundaries += [start + m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z0-9])', block[0])]
        boundaries.append(end)
        spans.extend((a, b) for a, b in zip(boundaries, boundaries[1:]) if text[a:b].strip())
    return spans


def select_window(query, text, limit):
    """Select a contiguous original span at paragraph/sentence boundaries.

    Prefer a preceding sentence when it fits, so a pronoun keeps its antecedent.
    Never make a long, cut sentence look like a complete source statement.
    """
    if len(text) <= limit:
        return text
    terms = set(re.findall(r'\w{3,}', query.casefold())) - {
        'the', 'what', 'which', 'this', 'that', 'does', 'from', 'with', 'how', 'according', 'give', 'find'}
    spans = text_spans(text)
    frequencies = {t: len(re.findall(r'\b' + re.escape(t) + r'\b', text, re.I)) for t in terms}
    candidates = []
    for i, (start, end) in enumerate(spans):
        if end-start > limit:
            continue
        first = max(0, i-1) if i and end-spans[i-1][0] <= limit else i
        for j in range(first, i+1):
            a = spans[j][0]
            b = end
            k = i+1
            while k < len(spans) and spans[k][1]-a <= limit:
                b = spans[k][1]
                k += 1
            words = set(re.findall(r'\w{3,}', text[a:b].casefold()))
            score = sum(1/frequencies[t] for t in terms & words if frequencies[t])
            candidates.append((score, b-a, -a, a, b))
    if candidates:
        *_, a, b = max(candidates)
        return text[a:b].strip()
    # An indivisible long sentence is explicitly truncated by the caller.
    # Its fragment is never converted to a complete answer unit by this helper.
    return text[:limit]


def table_structure(rows, declared_headers=None, external=False):
    """Resolve merged cells by geometry, preserving both owner and slot IDs.

    A second header row is inferred only when the first has horizontal spans.
    Empty cells remain empty; missing geometry is never forward-filled.
    """
    if not rows:
        return dict(header_rows=0, header_paths=[], cells=[])
    width = len(rows[0])

    def resolved(ri, ci):
        seen = set()
        while (ri, ci) not in seen:
            seen.add((ri, ci))
            if not (0 <= ri < len(rows) and 0 <= ci < len(rows[ri])):
                return '', None
            cell = rows[ri][ci]
            if cell.get('state') != 'merged':
                return ' '.join(cell.get('text', '').split()), [ri, ci]
            owner = cell.get('merged_owner')
            if not isinstance(owner, list) or len(owner) != 2:
                return '', None
            ri, ci = owner
        return '', None

    horizontal_header = any(c.get('state') == 'merged' and c.get('merged_owner', [None])[0] == 0
                            for c in rows[0])
    header_rows = 0 if external else (2 if horizontal_header and len(rows) > 2 else 1)
    paths = []
    for ci in range(width):
        labels = []
        if external and declared_headers and ci < len(declared_headers):
            labels.append(' '.join((declared_headers[ci] or '').split()))
        for ri in range(header_rows):
            label, _ = resolved(ri, ci)
            if label and label not in labels:
                labels.append(label)
        paths.append(labels or [f'Column {ci+1}'])
    cells = []
    for ri in range(header_rows, len(rows)):
        row = []
        for ci, cell in enumerate(rows[ri]):
            value, owner = resolved(ri, ci)
            row.append(dict(row=ri, column=ci+1, header_path=paths[ci], text=value,
                            state=cell['state'], bbox=cell.get('bbox'), owner=owner,
                            owner_bbox=rows[owner[0]][owner[1]].get('bbox') if owner else None))
        cells.append(row)
    return dict(header_rows=header_rows, header_paths=paths, cells=cells,
                header_basis='external_geometry' if external else 'geometric_first_rows')


def caption_bindings(blocks, regions, width, height):
    """Bind nearby caption blocks to one unambiguous figure by geometry.

    Ambiguous captions remain unbound. No OCR or model labels are invented.
    """
    bindings = {}
    for block in blocks:
        if len(block) < 5:
            continue
        x0, y0, x1, y1, text = block[:5]
        if not re.match(r'^\s*(?:(?:fig(?:ure)?|photo(?:graph)?|plate)\.?\s*\d|\d+\.\d+\s+[A-Z])', text, re.I):
            continue
        candidates = []
        for i, region in enumerate(regions):
            if region['kind'] not in ('image', 'vector'):
                continue
            a, b, c, d = region['bbox']
            overlap = max(0, min(x1, c)-max(x0, a))
            gap = max(y0-d, b-y1, 0)
            if overlap < .5*min(x1-x0, c-a) or gap > 42:
                continue
            # Captions inside chart regions are not neighboring figure captions.
            candidates.append((gap, i))
        candidates.sort()
        if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<8:
            continue
        _, i = candidates[0]
        region = regions[i]
        a, b, c, d = region['bbox']
        bindings.setdefault(i, []).append(dict(text=text.strip(), bbox=[x0,y0,x1,y1]))
    for i, captions in bindings.items():
        a, b, c, d = regions[i]['bbox']
        boxes = [item['bbox'] for item in captions]
        regions[i]['captions'] = captions
        regions[i]['context_bbox'] = [max(0,min([a]+[r[0] for r in boxes])-3),
            max(0,min([b]+[r[1] for r in boxes])-3), min(width,max([c]+[r[2] for r in boxes])+3),
            min(height,max([d]+[r[3] for r in boxes])+3)]
    return regions
