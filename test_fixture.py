import ast
import json
import tempfile
import unittest
from pathlib import Path
import fixture_run as another
import fixture as lens


class StructuralLens(unittest.TestCase):
    def test_roundtrip(self):
        for frame,names in lens.FRAMES.items():
            for rotate in [True,False]:
                back=lens.transform(ast.parse(lens.views(frame,rotate)[0]),names,lens.ROLES)
                self.assertEqual(ast.dump(back),ast.dump(lens.canonical(rotate)))
                self.assertEqual(lens.verify(frame,rotate),dict(passed=87,total=87))
        self.assertEqual(lens.views('Zoo')[0],lens.SOURCE)

    def test_wrong_assignment_is_not_silently_inverted(self):
        for frame in lens.FRAMES:
            for perm in lens.PERMS[1:]:
                self.assertLess(lens.verify(frame,False,perm)['passed'],87)

    def test_reference(self):
        original=lens.build('Zoo')
        # The cost is charged even if the remaining need was smaller.
        self.assertEqual(lens.run_case(original,'Zoo',[(True,3,1)],[3])[0]['left'],0)
        self.assertEqual(lens.run_case(original,'Zoo',[(True,4,5),(True,1,1)],[2])[0]['need'],[5,0])
        self.assertEqual(lens.run_case(original,'Zoo',[(False,1,1)],[1])[0]['left'],1)

    def test_shared_policy(self):
        for f in lens.atlas()['frames'].values():
            self.assertEqual([m['rounds'][-1]['need'] for m in f['modes']],[[0,9,9],[6,6,6]])

    def test_external_data_is_not_executed(self):
        source='raise Exception("</script><script>bad()</script>")'
        data=dict(external=dict(name='custom',views=lens.inspect_source(source)))
        self.assertEqual(data['external']['views'][0],source)
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'view.html'
            another.page(data,output)
            self.assertNotIn('</script><script>bad()',output.read_text(encoding='utf-8'))

    def test_navigation_and_balancing(self):
        def fake(prompt,options):
            wanted='Local:' if 'class Enclosure' in prompt else 'Commit'
            i=next((i for i,s in enumerate(options) if s.startswith(wanted)),0)
            return [int(j==i) for j in range(len(options))]
        with tempfile.TemporaryDirectory() as d:
            trial=another.explore(fake,'GPU',42,True,Path(d))
            self.assertEqual(trial['route'],['Fine','Local'])
            self.assertEqual(len(trial['comparisons']),4)
            self.assertEqual(len(trial['controls']),2)
            self.assertEqual(trial['controls'][0]['options'],trial['controls'][1]['options'])
            self.assertEqual(trial['selected']['p'],[1/6]*6)
            self.assertEqual(len(list(Path(d).iterdir())),1)

    def test_demo_matches_code(self):
        text=(lens.ROOT/'demo.js').read_text(encoding='utf-8')
        self.assertEqual(json.loads(text.split('=',1)[1][:-1]),lens.atlas())


if __name__=='__main__':
    unittest.main()
