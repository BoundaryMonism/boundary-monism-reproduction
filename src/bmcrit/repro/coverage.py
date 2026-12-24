"""Does a paper's README list every number the paper prints, and does a check compare each one?

    python -m bmcrit.repro.coverage PAPER.md papers/criterion/README.md

The README holds one table row per sentence that prints a number: location, statement, values, what reproduces it, where
the output is, and whether a check compares it. This program splits the manuscript into sentences, takes the numbers in
each (leaving out citations, section, table, figure and equation numbers, years and page ranges), and lists every number that
no row gives for that sentence, and every row that no check compares. It exits with status 1 when either list is non-empty.
"""
import re, sys

SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻', '0123456789-')
DROP = [r'<!--.*?-->', r'!\[[^\]]*\]\([^)]*\)', r'\[@?[\d,\s–-]+(?:, Eqs?\. [\d.]+)?\]', r'https?://\S+', r'\([^()]*\b(1[6-9]|20)\d\d[a-z]?\b[^()]*\)', r'\b(1[6-9]|20)\d\d[a-z]?\b',
        r'(Sections?|Tables?|Figures?|Appendi(x|ces)|Definitions?|Propositions?|Remarks?|Lemmas?|Theorems?|Corollar(y|ies)|Conjectures?|Steps?|Eqs?\.|Equations?|Cases?|Conditions?|Predictions?|Experiments?|Refs?\.|Protocols?)\s+[A-Z]?\.?[\d.]+(\s*(,|and|to|or|–)\s*[A-Z]?\.?[\d.]+)*',
        r'\b[A-Z]\.\d+(\.\d+)*']
NUM = re.compile(r'(?<![\w.^_{])(\d[\d,]*\.\d+|\d{1,3}(?:,\d{3})+|\d+)(?![\w]*[a-zA-Z_])')


def plain(s):
    """LaTeX to the README's plain notation"""
    s = s.replace('\\%', '%').replace('{,}', ',').replace('\\,', ' ')
    s = re.sub(r'10\^\{?(-?\d+)\}?', r'10e\1', s)
    s = re.sub(r'10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)', lambda m: '10e' + m.group(1).translate(SUP), s)
    return s


def numbers(s):
    """the printed numbers of a sentence that carry a result or a parameter: decimals, powers of ten, percentages,
    grouped thousands and integers of two digits or more"""
    s = plain(s)
    for p in DROP: s = re.sub(p, ' ', s, flags=re.S)
    out = ['10e' + m for m in re.findall(r'10e(-?\d+)', s)]; s = re.sub(r'10e-?\d+', ' ', s)
    s = re.sub(r'[_^]\{[^{}]*\}|[_^]\w', ' ', s)
    out += [m for m in NUM.findall(s) if '.' in m or ',' in m or len(m) > 1]
    return [x.rstrip(',') for x in out]


def sentences(path):
    text = open(path, encoding='utf-8').read()
    text = re.split(r'\n#+\s*(?:\d+\.?\s*)?References\b', text)[0]
    here = 'front'
    for block in re.split(r'\n\s*\n', text):
        h = re.match(r'#+\s*(.*)', block.strip())
        if h: here = h.group(1); continue
        if block.lstrip().startswith('|'): continue                       # tables have a row of their own
        for s in re.split(r'(?<=[.;:?!])\s+(?=[A-Z$*({\\-])', block.replace('\n', ' ')):
            if numbers(s): yield here, s.strip()


def readme_rows(path):
    for i, l in enumerate(open(path, encoding='utf-8'), 1):
        c = [x.strip() for x in l.strip().strip('|').split(' | ')]
        if l.startswith('|') and len(c) == 6 and c[0] != 'Location' and not c[0].startswith('---'): yield i, c


def main(paper, readme):
    rows = list(readme_rows(readme)); listed = {n for _, c in rows for n in numbers(c[1] + ' ; ' + c[2])}
    key = lambda x: re.sub(r'[^a-z0-9]', '', plain(re.sub(r'\\[a-z]+', '', x)).lower())
    by_text = [(key(c[1].split('…')[0]), set(numbers(c[1] + ' ; ' + c[2]))) for _, c in rows]
    def have(s):
        k = key(s); near = [v for t, v in by_text if len(t) > 11 and (t in k or k in t or t[:40] == k[:40])]
        return set().union(*near) if near else listed          # a sentence no row quotes is matched against every row
    lost = [(h, s, [n for n in numbers(s) if n not in have(s)]) for h, s in sentences(paper)]
    lost = [x for x in lost if x[2]]
    done = re.compile(r'(yes|every entry|redrawn|—$)')
    open_ = [(i, c) for i, c in rows if not done.match(c[5]) or 'to be filled' in c[3] or (c[5] == '—' and not re.match(r'(no computation|the cited source)', c[3]))]
    for h, s, n in lost: print('NOT LISTED  [%s] %s\n            %s' % (h[:50], ', '.join(n), s[:200]))
    for i, c in open_: print('NOT COMPARED  line %d [%s] %s' % (i, c[0], c[1][:120]))
    print('%d rows; %d sentences print a number no row lists; %d rows no check compares' % (len(rows), len(lost), len(open_)))
    return 1 if lost or open_ else 0


if __name__ == '__main__': sys.exit(main(*sys.argv[1:3]))
