"""Structural zoom. Only the bundled, hash-checked fixture is ever executed."""
import ast
import copy
import hashlib
import itertools
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SOURCE = (ROOT / 'zoo.py').read_text(encoding='utf-8')
FIXTURE = 'f17a83fb038b49a514433de9d469a4885a99afc42bd8859a5ce1d5717cacf511'
ROLES = 'Container tag cap env_scalar items allocate pool item kind cost deficit TARGET'.split()
FRAMES = {
    'Zoo': 'Enclosure species max_animals temp_c residents feed meat_kg animal diet ration hunger carnivore',
    'GPU': 'GPUNode model max_jobs temperature_c jobs dispatch token_budget job queue_class chunk_tokens remaining_tokens inference',
    'Warehouse': 'Warehouse site max_orders ambient_c orders pack available_boxes order service boxes_per_batch boxes_outstanding priority',
    'Microgrid': 'Microgrid zone max_devices air_temp_c devices supply available_wh device circuit draw_wh unmet_wh essential',
}
FRAMES = {k:v.split() for k,v in FRAMES.items()}
LEVELS = ['Fine','Local','Region','Orbit']
PERMS = list(itertools.permutations(range(3)))
IDENTITY = (0,1,2)


class Rename(ast.NodeTransformer):
    """Closed vocabulary, not a scope-aware general Python refactorer."""
    def __init__(self, source, target):
        self.names = dict(zip(source[:-1],target[:-1],strict=True))
        self.old, self.new = source[-1],target[-1]

    def generic_visit(self, node):
        for field in ('id','arg','attr','name'):
            val = getattr(node,field,None)
            if val in self.names:
                setattr(node,field,self.names[val])
        if isinstance(node,ast.Constant) and node.value == self.old:
            node.value = self.new
        return super().generic_visit(node)


def transform(tree, source, target):
    return Rename(source,target).visit(copy.deepcopy(tree))


def canonical(rotate=False):
    if hashlib.sha256(SOURCE.encode()).hexdigest() != FIXTURE:
        raise ValueError('Bundled zoo.py changed; use --source for inspection only.')
    tree = transform(ast.parse(SOURCE),FRAMES['Zoo'],ROLES)
    if rotate:
        body = tree.body[0].body[1].body
        body.insert(-1,ast.parse('if self.items:\n    self.items.append(self.items.pop(0))').body[0])
    return tree


def translated(frame, rotate=False, assignment=IDENTITY):
    names = FRAMES[frame][:]
    names[8:11] = [names[8+i] for i in assignment]
    return transform(canonical(rotate),ROLES,names)


def views(frame, rotate=False):
    raw = SOURCE if frame=='Zoo' and not rotate else ast.unparse(translated(frame,rotate))
    loop = canonical(rotate).body[0].body[1].body[0]
    branch = loop.body[0]
    region = '\n'.join([
        'Container / one pass', 'Stored: cap, env_scalar (neither read)',
        'Input: pool, ordered items', 'For each item:', '  If '+ast.unparse(branch.test),
        *['    '+ast.unparse(s) for s in branch.body],
        'Rotate items left by one after each pass.' if rotate else 'Keep the same order.',
        'Output: remaining pool. Mutates items in place.'])
    orbit = ('One finite resource → ordered, category-filtered consumers.\n'
             'Only complete grants. Each grant debits its full size, even if need is smaller.\n'
             + ('First position rotates between passes.' if rotate else 'Fixed priority across passes.'))
    return [raw,ast.unparse(canonical(rotate)),region,orbit]


def inspect_source(source):
    """Read-only generic view; never compile or execute external code."""
    tree = ast.parse(source)
    class Mask(ast.NodeTransformer):
        def __init__(self):
            self.table = {}
        def generic_visit(self,node):
            for field in ('name','id','arg','attr'):
                name = getattr(node,field,None)
                if isinstance(name,str) and name not in ('self','__init__'):
                    setattr(node,field,self.table.setdefault(name,'v'+str(len(self.table))))
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                node.value = 'TEXT'
            return super().generic_visit(node)
    local = Mask().visit(tree)
    lines = []
    for n in ast.walk(local):
        if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
            lines.append(ast.unparse(n).splitlines()[len(n.decorator_list)])
        elif isinstance(n,ast.Call):
            lines.append('  call '+ast.unparse(n.func))
    counts = {k.__name__:sum(isinstance(n,k) for n in ast.walk(local))
              for k in (ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef,ast.If,ast.For,ast.While,ast.Call,ast.Return)}
    return [source,ast.unparse(local),'\n'.join(lines) or 'No declarations or calls.',
            '\n'.join(f'{k}: {v}' for k,v in counts.items())]


def build(frame,rotate=False,assignment=IDENTITY):
    if tuple(assignment) not in PERMS:
        raise ValueError('Not a field permutation')
    ns = {'__builtins__':{'__build_class__':__build_class__,'max':max},'__name__':'fixture'}
    exec(compile(ast.unparse(translated(frame,rotate,assignment)),'fixture','exec'),ns)
    return ns[FRAMES[frame][0]]


def run_case(cls,frame,rows,budgets):
    f = FRAMES[frame]
    obj = cls('demo',8,20)
    items = [SimpleNamespace(**dict(zip(f[8:11],(f[-1] if eligible else 'other',cost,need))))
             for eligible,cost,need in rows]
    setattr(obj,f[4],items[:])
    result = []
    for budget in budgets:
        order = [next(i for i,item in enumerate(items) if item is a) for a in getattr(obj,f[4])]
        left = getattr(obj,f[5])(budget)
        result.append(dict(left=left,order=order,need=[getattr(a,f[10]) for a in items]))
    return result


def verify(frame,rotate=False,assignment=IDENTITY):
    # Compare through independently named public fields, not via the proposed inverse.
    actual = build(frame,rotate,assignment)
    source = build('Zoo',rotate)
    failures = 0
    cases = [([], [0]), ([(True,3,1)], [3]), ([(True,4,8),(True,1,2)], [2,3])]
    for a,b,n,budget in itertools.product([False,True],[False,True],[0,2,6],range(7)):
        cases.append(([(a,2,n),(b,3,8),(True,1,3)],[budget,budget]))
    for rows,budgets in cases:
        expected = run_case(source,'Zoo',rows,budgets)
        try:
            got = run_case(actual,frame,rows,budgets)
        except (TypeError,AttributeError):
            got = None
        failures += got != expected
    return dict(passed=len(cases)-failures,total=len(cases))


def atlas():
    out = {}
    for frame,names in FRAMES.items():
        modes = []
        for rotate in [False,True]:
            cls = build(frame,rotate)
            modes.append(dict(views=views(frame,rotate),checks=verify(frame,rotate),
                rounds=run_case(cls,frame,[(True,3,9)]*3,[3]*3)))
        out[frame]=dict(names=names,modes=modes)
    return dict(roles=ROLES,frames=out)
