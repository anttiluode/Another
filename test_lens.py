import ast
import unittest
import lens
import another

PROGRAMS = {
 'zoo': open('zoo.py').read(),
 'dataclass': '''
import math
from dataclasses import dataclass
@dataclass
class Order:
    sku: str
    qty: int
    price: float
def total(orders, tax=0.2):
    s = 0
    for o in orders:
        if o.qty > 0:
            s += o.qty * o.price
    return math.floor(s * (1 + tax))
''',
 'while_try': '''
def poll(queue, limit):
    n = 0
    while queue and n < limit:
        try:
            item = queue.pop()
            print("got", item)
        except IndexError:
            break
        n += 1
    return [i * 2 for i in range(n)]
''',
}


class General(unittest.TestCase):
    def test_all_programs_all_frames(self):
        for name, src in PROGRAMS.items():
            for frame in lens.FRAMES:
                r = lens.analyse(src, frame)
                self.assertTrue(r['ok'], name)
                self.assertTrue(all(r['pan']['checks'].values()), (name, frame, r['pan']['checks']))
                ast.parse(r['pan']['code'])

    def test_local_removes_author_words_and_keeps_library(self):
        r = lens.analyse(PROGRAMS['dataclass'], 'Zoo')
        local = r['views']['Local']
        for w in ('Order', 'sku', 'qty', 'price', 'orders', 'total'):
            self.assertNotIn(w, local)
        for w in ('math.floor', 'dataclass'):
            self.assertIn(w, local)
        self.assertNotIn('str', {m for m in r['slots']})

    def test_builtin_methods_and_names_kept(self):
        local = lens.analyse(PROGRAMS['while_try'], 'GPU')['views']['Local']
        for w in ('pop', 'IndexError', 'range', 'print'):
            self.assertIn(w, local)

    def test_same_structure_different_names_same_local(self):
        a = 'def f(x):\n    t = 0\n    for i in x:\n        t += i\n    return t\n'
        b = 'def g(rows):\n    acc = 0\n    for r in rows:\n        acc += r\n    return acc\n'
        self.assertEqual(lens.canonical(a), lens.canonical(b))
        c = b.replace('acc += r', 'acc -= r')
        self.assertNotEqual(lens.canonical(a), lens.canonical(c))

    def test_orbit_distinguishes_shapes(self):
        o = {k: lens.analyse(v, 'GPU')['views']['Orbit'] for k, v in PROGRAMS.items()}
        self.assertEqual(len(set(o.values())), 3)

    def test_syntax_error_reported_not_raised(self):
        r = lens.analyse('def (:\n', 'GPU')
        self.assertFalse(r['ok'])

    def test_never_executes(self):
        r = lens.analyse('raise SystemExit("executed")\nopen("/tmp/should_not_exist_another","w")\n', 'GPU')
        self.assertTrue(r['ok'])
        import os
        self.assertFalse(os.path.exists('/tmp/should_not_exist_another'))

    def test_custom_frame_and_collision_with_kept_name(self):
        src = 'import math\ndef f(a):\n    return math.sqrt(a)\n'
        code, mapping, problems = lens.pan(src, dict(f=['math'], p=['x']))
        self.assertNotEqual(mapping['f'], 'math')
        self.assertTrue(problems)
        self.assertTrue(all(lens.check_pan(src, code, mapping).values()))

    def test_run_wrapper_has_diffs(self):
        r = another.run(PROGRAMS['zoo'], 'Warehouse')
        self.assertIn('Fine->Local', r['diffs'])
        self.assertTrue(r['pan']['diff'])


if __name__ == '__main__':
    unittest.main()
