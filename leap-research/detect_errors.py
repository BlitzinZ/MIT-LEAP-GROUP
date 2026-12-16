"""Offline heuristic checks; flags are not proof of transcription errors."""
import argparse, csv, re
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent

# Conservative typo list, not an exhaustive LaTeX command dictionary.
TYPOS = {'fracc','sqrtt','textt','begn','alhpa','lamda','thetha','rigth','lefft'}

def check(text):
    flags = []
    def add(code, line, detail): flags.append((code, line, detail))
    if len(text.strip()) < 40: add('short', 1, 'Fewer than 40 characters; may be a sparse page')
    stack = []
    pairs = {r'\)':r'\(', r'\]':r'\[', '}':'{'}
    for m in re.finditer(r'\\[()\[\]{}]|[{}]', text):
        token = m.group(); line = text.count('\n',0,m.start())+1
        if token in (r'\(',r'\[','{'): stack.append((token,line))
        elif token in pairs:
            if stack and stack[-1][0] == pairs[token]: stack.pop()
            else: add('delimiter',line,'Unexpected '+token)
    for token,line in stack: add('delimiter',line,'Unclosed '+token)
    seen = set()
    for i,line in enumerate(text.splitlines(),1):
        for cmd in re.findall(r'\\([A-Za-z]+)',line):
            if cmd in TYPOS: add('command_typo',i,'Possible misspelled command: '+cmd)
        if re.search(r'(?<!\\)[_^]\s*(?:[})]|$)',line): add('script',i,'Possible missing subscript/superscript value')
        if re.search(r'\w\s*\*\*\s*\d',line): add('python_math',i,'Python-style exponentiation')
        if re.search(r'(?<!\\)\$',line): add('math_style',i,'Dollar math delimiter; expected LaTeX parenthesis/bracket style')
        if '[unclear' in line.lower(): add('unclear',i,'Model marked source uncertain')
        if '```' in line: add('code_fence',i,'Unexpected code fence')
        normalized = ' '.join(line.split())
        if len(normalized)>=30 and normalized in seen: add('duplicate',i,'Repeated long line; may be intentional')
        seen.add(normalized)
    return flags

def review(root):
    files = sorted(root.rglob('*_transcription.md')) if root.is_dir() else [root]
    rows = []; groups = defaultdict(list)
    for p in files:
        text = p.read_text(encoding='utf-8'); label = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        rows.extend((label,*f) for f in check(text))
        m = re.match(r'(.+)_page_(\d+)_transcription\.md$',p.name)
        if m: groups[(p.parent,m[1])].append((p,label,text))
    for pages in groups.values():
        counts = Counter(); occurrences = defaultdict(list)
        for p,label,text in pages:
            for i,line in enumerate(text.splitlines(),1):
                for base,sub in re.findall(r'\b([A-Za-z])_\{?([ia])\}?(?![A-Za-z])',line):
                    counts[base,sub]+=1; occurrences[base,sub].append((label,i))
        for (base,sub),n in counts.items():
            other = 'a' if sub=='i' else 'i'
            if n==1 and counts[base,other]>=3:
                label,i=occurrences[base,sub][0]; rows.append((label,'notation_shift',i,f'{base}_{sub} appears once; {base}_{other} appears {counts[base,other]} times in document; verify visually'))
    return files, sorted(set(rows))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'outputs'/'vision')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs'/'error_report.csv')
    args=parser.parse_args(); files,rows=review(args.input.resolve())
    if not files: parser.error('No transcription files found')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['file','check','line','reason']); w.writerows(rows)
    print(f'Checked {len(files)} files; {len(rows)} potential issues. Report: {args.output}')
if __name__=='__main__': main()
