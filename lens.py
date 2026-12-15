"""General structural lens over ANY pasted Python source.

Nothing here executes the pasted code. It only parses it.

Four views of the same source:
  Fine    the text exactly as pasted
  Local   same control flow, every name the author chose replaced by a typed slot
          (T1 classes, f1 functions, p1 parameters, v1 variables, a1 attributes,
          S1 string literals).  Builtins, imports and library names are left alone.
  Region  generated per-function summary: what it reads, writes, branches on, calls.
  Orbit   control-flow skeleton only: loop{ if{ set set } ret }

Pan:  give Local's slots another domain's vocabulary (a "frame") and the program
is materialised again as real code in that domain.  Zoom back in = Pan.

Checks that are made (all deterministic, none run the code):
  * round trip: renaming back to the original names gives back the exact AST
  * pan check : the materialised program parses and has the same Local view
                (so it is the same structure, renamed)
  * collisions: no frame name clashes with a name that was left untouched

What is NOT checked: that the renamed program still behaves the same. Names that
are looked up dynamically (getattr, string keys, **kwargs, eval, JSON field names)
are not tracked, and the renaming is consistent-by-identifier, not full scope
analysis (a local called `max` shadowing the builtin is renamed everywhere).
"""
import ast
import builtins
import difflib
import re

LEVELS = ['Fine', 'Local', 'Region', 'Orbit']
KINDS = {'T': 'class', 'f': 'function', 'p': 'parameter', 'v': 'variable', 'a': 'attribute'}

FRAMES = {
    'Zoo': dict(T=['Enclosure', 'Habitat', 'Keeper', 'Zoo', 'Aviary', 'Reserve'],
                f=['feed', 'rotate_animals', 'clean', 'admit', 'release', 'inspect', 'count_animals', 'breed'],
                p=['meat_kg', 'animal', 'species', 'ration', 'water_l', 'hay_kg', 'zone', 'day'],
                v=['hungry', 'fed', 'resident', 'keeper_log', 'total_meat', 'cage', 'visitor', 'pen'],
                a=['residents', 'ration', 'hunger', 'diet', 'max_animals', 'temp_c', 'species', 'keeper']),
    'GPU': dict(T=['Scheduler', 'Device', 'Stream', 'Cluster', 'Kernel', 'Pool'],
                f=['dispatch', 'launch', 'drain', 'submit', 'evict', 'profile', 'count_jobs', 'sync'],
                p=['free_mb', 'job', 'tenant', 'quota', 'budget_ms', 'slots', 'node', 'tick'],
                v=['starved', 'served', 'tenant_job', 'run_log', 'total_mb', 'queue_slot', 'client', 'lane'],
                a=['jobs', 'quota', 'starvation', 'priority', 'max_jobs', 'temp_c', 'tenant', 'owner']),
    'Warehouse': dict(T=['Dock', 'Aisle', 'Picker', 'Depot', 'Rack', 'Yard'],
                      f=['load', 'restock', 'sweep', 'receive', 'ship', 'audit', 'count_pallets', 'merge'],
                      p=['stock_units', 'pallet', 'sku', 'batch', 'volume_m3', 'crates', 'bay', 'shift'],
                      v=['short', 'filled', 'order_line', 'dock_log', 'total_units', 'bin_slot', 'buyer', 'row'],
                      a=['pallets', 'batch', 'shortage', 'priority', 'max_pallets', 'temp_c', 'sku', 'foreman']),
    'Microgrid': dict(T=['Feeder', 'Battery', 'Inverter', 'Grid', 'Meter', 'Bus'],
                      f=['balance', 'charge', 'shed', 'connect', 'trip', 'survey', 'count_loads', 'sync_phase'],
                      p=['spare_kw', 'load', 'circuit', 'demand', 'volts', 'strings', 'phase', 'cycle'],
                      v=['deficit', 'supplied', 'branch_load', 'event_log', 'total_kw', 'tap', 'consumer', 'line'],
                      a=['loads', 'demand', 'deficit', 'priority', 'max_loads', 'temp_c', 'circuit', 'operator']),
}

_KIND_RANK = {'T': 0, 'f': 1, 'p': 2, 'v': 3, 'a': 4}
_METHODS = set()
for _t in (str, bytes, list, dict, set, frozenset, tuple, int, float, complex, object):
    _METHODS |= set(dir(_t))


def _root(n):
    while isinstance(n, (ast.Attribute, ast.Call, ast.Subscript)):
        n = n.value if not isinstance(n, ast.Call) else n.func
    return n.id if isinstance(n, ast.Name) else None


_BUILTINS = set(dir(builtins)) | {'self', 'cls', '__name__', '__init__', '__main__'}


# ----------------------------------------------------------------------- tables
class Table:
    """identifier -> (kind, index).  Names and attributes share one injective map."""

    def __init__(self, tree):
        self.kind = {}     # identifier -> kind letter
        self.order = []    # identifiers in first-definition order
        self.kept = set()  # identifiers seen but left alone (builtins, imports, library)
        self._collect(tree)
        self.index = {}
        count = {k: 0 for k in KINDS}
        for name in self.order:
            k = self.kind[name]
            count[k] += 1
            self.index[name] = count[k]

    def _def(self, name, kind):
        if name in ('self', 'cls') or (name.startswith('__') and name.endswith('__')):
            return
        if name not in self.kind:
            self.kind[name] = kind
            self.order.append(name)
        elif _KIND_RANK[kind] < _KIND_RANK[self.kind[name]]:
            self.kind[name] = kind

    def _collect(self, tree):
        imported = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imported |= {(a.asname or a.name).split('.')[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                imported |= {a.asname or a.name for a in n.names}
        self.kept = imported
        class_fields = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef):
                for s in n.body:
                    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                        class_fields.add(s.target.id)
                    elif isinstance(s, ast.Assign):
                        class_fields |= {t.id for t in s.targets if isinstance(t, ast.Name)}

        def visit(n):
            if isinstance(n, ast.ClassDef):
                self._def(n.name, 'T')
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._def(n.name, 'f')
                a = n.args
                for x in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
                    self._def(x.arg, 'p')
            elif isinstance(n, ast.Lambda):
                a = n.args
                for x in a.posonlyargs + a.args + a.kwonlyargs:
                    self._def(x.arg, 'p')
            elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                self._def(n.id, 'a' if n.id in class_fields else 'v')
            elif isinstance(n, ast.Attribute):
                if isinstance(n.ctx, ast.Store):
                    self._def(n.attr, 'a')
                elif n.attr not in _METHODS and _root(n) not in imported:
                    self._def(n.attr, 'a')  # field of an object we never saw built
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                for x in n.names:
                    self._def(x, 'v')
            for c in ast.iter_child_nodes(n):
                visit(c)
        visit(tree)
        # imported names are never renamed. A local that shadows a builtin IS renamed (documented limit)
        for name in list(self.kind):
            if name in imported:
                del self.kind[name]
                self.order.remove(name)

    def slot(self, name):
        k = self.kind[name]
        return f'{k}{self.index[name]}' if k != 'T' else f'T{self.index[name]}'


# ----------------------------------------------------------------------- renaming
class _Rename(ast.NodeTransformer):
    def __init__(self, mapping, strings=None):
        self.m = mapping
        self.strings = strings  # None = leave strings alone, else dict value->label

    def _r(self, name):
        return self.m.get(name, name)

    def visit_Name(self, n):
        n.id = self._r(n.id)
        return n

    def visit_Attribute(self, n):
        self.generic_visit(n)
        n.attr = self._r(n.attr)
        return n

    def visit_arg(self, n):
        n.arg = self._r(n.arg)
        self.generic_visit(n)
        return n

    def visit_keyword(self, n):
        if n.arg:
            n.arg = self._r(n.arg)
        self.generic_visit(n)
        return n

    def visit_FunctionDef(self, n):
        n.name = self._r(n.name)
        self.generic_visit(n)
        return n

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, n):
        n.name = self._r(n.name)
        self.generic_visit(n)
        return n

    def visit_Global(self, n):
        n.names = [self._r(x) for x in n.names]
        return n

    visit_Nonlocal = visit_Global

    def visit_Constant(self, n):
        if self.strings is not None and isinstance(n.value, str):
            n.value = self.strings.setdefault(n.value, f'S{len(self.strings) + 1}')
        return n


def _clean(tree):
    return ast.fix_missing_locations(tree)


def parse(source):
    try:
        return ast.parse(source), None
    except SyntaxError as e:
        return None, f'line {e.lineno}: {e.msg}'


def local_map(table):
    return {n: table.slot(n) for n in table.order}


def local_view(source, table=None):
    tree, err = parse(source)
    if err:
        return None
    table = table or Table(tree)
    tree = _Rename(local_map(table), strings={}).visit(tree)
    return ast.unparse(_clean(tree))


def canonical(source):
    """Local view of any source; two programs with equal canonical() are the same structure."""
    return local_view(source)


# ----------------------------------------------------------------------- region / orbit
def _skeleton(stmts):
    out = []
    for s in stmts:
        if isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            out.append('loop{' + ' '.join(_skeleton(s.body)) + '}')
        elif isinstance(s, ast.If):
            t = 'if{' + ' '.join(_skeleton(s.body)) + '}'
            if s.orelse:
                t += 'else{' + ' '.join(_skeleton(s.orelse)) + '}'
            out.append(t)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            out.append('with{' + ' '.join(_skeleton(s.body)) + '}')
        elif isinstance(s, ast.Try):
            out.append('try{' + ' '.join(_skeleton(s.body)) + '}')
        elif isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            out.append('set')
        elif isinstance(s, ast.Return):
            out.append('ret')
        elif isinstance(s, ast.Raise):
            out.append('raise')
        elif isinstance(s, ast.Expr):
            out.append('call' if isinstance(s.value, ast.Call) else 'expr')
        elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append('def{' + ' '.join(_skeleton(s.body)) + '}')
        elif isinstance(s, (ast.Break, ast.Continue, ast.Pass)):
            out.append(type(s).__name__.lower())
    return out


def _functions(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield n


def region_view(source, table=None):
    tree, err = parse(source)
    if err:
        return None
    table = table or Table(tree)
    tree = _clean(_Rename(local_map(table), strings={}).visit(tree))
    lines = []
    owner = {}
    for c in ast.walk(tree):
        if isinstance(c, ast.ClassDef):
            for s in c.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    owner[id(s)] = c.name
    for fn in _functions(tree):
        head = f'{owner[id(fn)]}.' if id(fn) in owner else ''
        params = [a.arg for a in fn.args.args if a.arg not in ('self', 'cls')]
        lines.append(f'{head}{fn.name}({", ".join(params)})')
        reads, writes, calls, conds, loops = [], [], [], [], []
        rets = 0
        for n in ast.walk(fn):
            if n is fn:
                continue
            if isinstance(n, ast.Attribute):
                (writes if isinstance(n.ctx, ast.Store) else reads).append(ast.unparse(n))
            elif isinstance(n, ast.Call):
                calls.append(ast.unparse(n.func))
            elif isinstance(n, (ast.If, ast.While)):
                conds.append(ast.unparse(n.test))
            elif isinstance(n, (ast.For, ast.AsyncFor)):
                loops.append(f'{ast.unparse(n.target)} in {ast.unparse(n.iter)}')
            elif isinstance(n, ast.Return):
                rets += 1
        uniq = lambda xs: list(dict.fromkeys(xs))
        reads = [r for r in uniq(reads) if r not in writes]
        for label, items in (('loops over', uniq(loops)), ('branches on', uniq(conds)),
                             ('writes', uniq(writes)), ('reads', reads), ('calls', uniq(calls))):
            if items:
                lines.append(f'  {label}: ' + '; '.join(items))
        if rets:
            lines.append(f'  returns: {rets} point(s)')
    if not lines:
        lines.append('(no functions; top level has ' + ' '.join(_skeleton(tree.body)) + ')')
    return '\n'.join(lines)


def orbit_view(source, table=None):
    tree, err = parse(source)
    if err:
        return None
    table = table or Table(tree)
    ltree = _clean(_Rename(local_map(table), strings={}).visit(tree))
    lines = []
    for fn in _functions(ltree):
        lines.append(f'{fn.name} = ' + ' '.join(_skeleton(fn.body)))
    top = _skeleton([s for s in ltree.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))])
    if top:
        lines.append('top = ' + ' '.join(top))
    n_state = len({n for n in table.order if table.kind[n] == 'a'})
    lines.append(f'-- {sum(1 for _ in _functions(ltree))} functions, {n_state} state slots')
    return '\n'.join(lines)


# ----------------------------------------------------------------------- pan
def frame_names(frame):
    if isinstance(frame, str):
        frame = FRAMES[frame]
    return frame


def pan(source, frame, table=None):
    """Materialise the source's structure in another domain. Returns (code, mapping, problems)."""
    tree, err = parse(source)
    if err:
        return None, {}, [f'syntax error {err}']
    table = table or Table(tree)
    frame = frame_names(frame)
    mapping, used, problems = {}, set(), []
    reserved = _BUILTINS | table.kept | {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in table.kind}
    for name in table.order:
        k, i = table.kind[name], table.index[name]
        pool = frame.get(k) or []
        cand = pool[i - 1] if i <= len(pool) else f'{KINDS[k]}_{i}'
        base, j = cand, 2
        while cand in used or cand in reserved:
            cand = f'{base}_{j}'
            j += 1
            if j == 3:
                problems.append(f'{name}: {base!r} clashed, used {cand!r}')
        used.add(cand)
        mapping[name] = cand
    # attributes and methods share the identifier map, so clashes across namespaces are impossible
    out = _clean(_Rename(mapping).visit(ast.parse(source)))
    return ast.unparse(out), mapping, problems


def check_pan(source, code, mapping):
    """Deterministic checks. None of them run code."""
    results = {}
    tree, err = parse(code)
    results['parses'] = err is None
    if err:
        return results
    results['same_structure'] = canonical(code) == canonical(source)
    inverse = {v: k for k, v in mapping.items()}
    back = _clean(_Rename(inverse).visit(ast.parse(code)))
    results['round_trip_exact'] = ast.dump(back) == ast.dump(ast.parse(source))
    results['injective'] = len(set(mapping.values())) == len(mapping)
    return results


# ----------------------------------------------------------------------- measuring the change
_WORD = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')


def measure(source, views):
    """What does each lens do to the context? Counts only, nothing interpreted."""
    tree, _ = parse(source)
    table = Table(tree)
    domain = set(table.order)
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            domain |= {w for w in _WORD.findall(n.value) if len(w) > 2}
    rows = []
    for name, text in views.items():
        words = _WORD.findall(text)
        rows.append(dict(view=name, chars=len(text), lines=text.count('\n') + 1, words=len(words),
                         distinct_words=len(set(words)),
                         author_words_left=len(domain & set(words)),
                         author_words_total=len(domain)))
    return rows


def diff(a, b, name_a='A', name_b='B'):
    return '\n'.join(difflib.unified_diff(a.splitlines(), b.splitlines(), name_a, name_b, lineterm='', n=1))


def analyse(source, frame='GPU'):
    tree, err = parse(source)
    if err:
        return dict(ok=False, error=err)
    table = Table(tree)
    code, mapping, problems = pan(source, frame, table)
    views = {'Fine': source, 'Local': local_view(source, table),
             'Region': region_view(source, table), 'Orbit': orbit_view(source, table)}
    panned = dict(code=code, mapping=mapping, problems=problems, checks=check_pan(source, code, mapping))
    return dict(ok=True, views=views, pan=panned, metrics=measure(source, {**views, f'Pan:{frame}': code}),
                slots={n: table.slot(n) for n in table.order}, kept=sorted(table.kept))
