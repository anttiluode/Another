"""Another: zoom out, change domains, zoom in. No model needed for the viewer."""
import argparse
import ast
import json
import random
import re
import time
import webbrowser
from pathlib import Path
import fixture as lens


class Qwen:
    def __init__(self,model,device):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.torch=torch
        self.tok=AutoTokenizer.from_pretrained(model)
        device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net=AutoModelForCausalLM.from_pretrained(model,
            dtype=torch.bfloat16 if device.startswith('cuda') else torch.float32,
            attn_implementation='sdpa').to(device).eval()
        letters=[self.tok.encode(' '+c,add_special_tokens=False) for c in 'ABCDEF']
        if not all(len(x)==1 for x in letters) or len({x[0] for x in letters})!=6:
            raise ValueError('This tokenizer needs different answer labels.')
        self.ids=[x[0] for x in letters]

    def __call__(self,prompt,options):
        text = prompt+'\n'+'\n'.join(f'{chr(65+i)}. {s}' for i,s in enumerate(options))
        text = self.tok.apply_chat_template([dict(role='user',content=text+'\nChoose one letter.')],
                    tokenize=False,add_generation_prompt=True,enable_thinking=False)+'Answer:'
        x=self.torch.tensor([self.tok.encode(text,add_special_tokens=False)],device=self.net.device)
        with self.torch.inference_mode():
            scores=self.net(x,use_cache=False).logits[0,-1,self.ids[:len(options)]]
        return scores.float().softmax(0).cpu().tolist()


def decide(brain,prompt,options,rotations):
    total=[0.0]*len(options)
    for shift in range(rotations):
        order=[(i+shift)%len(options) for i in range(len(options))]
        for i,p in zip(order,brain(prompt,[options[j] for j in order]),strict=True):
            total[i]+=p/rotations
    return max(range(len(total)),key=total.__getitem__),total


def explore(brain,frame,seed,balanced,folder):
    rng=random.Random(seed)
    images=lens.views('Zoo')
    target=lens.FRAMES[frame]
    task=f'Port an allocator to {frame}. Map three consumer fields to the correct target names.'
    menu=['Fine: original code','Local: role-based code','Region: update equations','Orbit: mechanism only']
    rng.shuffle(menu)
    route=[0]
    decisions=[]
    # Fresh prompt per step: only the current projection, never accumulated code.
    for _ in range(2):
        actions=['Commit from this view']+[m for m in menu if m.split(':')[0]!=lens.LEVELS[route[-1]]]
        rng.shuffle(actions)
        i,p=decide(brain,task+'\n'+images[route[-1]]+'\nChoose your next view or commit.',
                   actions,len(actions) if balanced else 1)
        decisions.append(dict(options=actions,p=p))
        if actions[i].startswith('Commit'):
            break
        route.append(lens.LEVELS.index(actions[i].split(':')[0]))
    order=list(range(3))
    rng.shuffle(order)
    perms=lens.PERMS[:]
    rng.shuffle(perms)
    rows=[]
    for level,image in enumerate(images):
        fields=[lens.FRAMES['Zoo'][8:11],lens.ROLES[8:11],lens.ROLES[8:11],
                ['category','grant size','outstanding need']][level]
        options=['; '.join(fields[k]+' → '+target[8+perm[k]] for k in order) for perm in perms]
        i,p=decide(brain,task+'\n'+image+'\nWhich mapping preserves the behavior?',
                   options,6 if balanced else 1)
        assignment=perms[i]
        check=lens.verify(frame,False,assignment)
        rows.append(dict(view=lens.LEVELS[level],mapping=options[i],p=p,options=options,
                         assignment=assignment,correct=assignment==lens.IDENTITY,**check))
    # Does code help at all when the source identifiers cannot give away the answer?
    labels=['field_'+str(i) for i in range(3)]
    rng.shuffle(labels)
    mapping=dict(zip(lens.ROLES[8:11],labels))
    masked=re.sub(r'\b(kind|cost|deficit)\b',lambda m:mapping[m[0]],images[1])
    options=['; '.join(labels[k]+' → '+target[8+perm[k]] for k in order) for perm in perms]
    controls=[]
    for name,context in [('Opaque',masked),('No code','No source supplied.')]:
        i,p=decide(brain,task+'\n'+context+'\nWhich mapping preserves the behavior?',
                   options,6 if balanced else 1)
        controls.append(dict(view=name,context=context,options=options,p=p,correct=perms[i]==lens.IDENTITY,
                             mapping=options[i]))
    selected=rows[route[-1]]
    stem=frame.lower()
    code=ast.unparse(lens.translated(frame,False,selected['assignment']))
    # A rejected draft never overwrites the verified reference.
    suffix='.py' if selected['correct'] and selected['passed']==selected['total'] else '.rejected.txt'
    (folder/(stem+suffix)).write_text(code+'\n',encoding='utf-8')
    return dict(frame=frame,route=[lens.LEVELS[i] for i in route],decisions=decisions,
                comparisons=rows,controls=controls,selected=selected,code=code)


def page(payload,destination):
    template=(lens.ROOT/'index.html').read_text(encoding='utf-8')
    js=json.dumps(payload,ensure_ascii=True).replace('<',r'\u003c')
    destination.write_text(template.replace('<script src="demo.js"></script>',
                           '<script>const ATLAS='+js+';</script>'),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qwen',action='store_true',help='Navigate and attempt target mappings with Qwen')
    parser.add_argument('--model',default='Qwen/Qwen3-1.7B')
    parser.add_argument('--device')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--balanced',action='store_true',help='Rotate answer positions before choosing')
    parser.add_argument('--source',type=Path,help='Inspect an arbitrary Python file, read only')
    parser.add_argument('--no-open',action='store_true')
    a=parser.parse_args()
    if a.qwen and a.source:
        parser.error('Custom sources are inspect-only; use --qwen separately on the verified fixture.')
    folder=lens.ROOT/'runs'/(time.strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000))
    folder.mkdir(parents=True,exist_ok=False)
    data=lens.atlas()
    if a.source:
        data['external']=dict(name=a.source.name,views=lens.inspect_source(a.source.read_text(encoding='utf-8-sig')))
    if a.qwen:
        brain=Qwen(a.model,a.device)
        data.update(model=a.model,seed=a.seed,balanced=a.balanced,trials=[])
        for k,frame in enumerate(list(lens.FRAMES)[1:]):
            result=explore(brain,frame,a.seed+k,a.balanced,folder)
            data['trials'].append(result)
            print(frame,' -> '.join(result['route']),result['selected']['mapping'])
            print('  ',{r['view']:r['passed'] for r in result['comparisons']},'of 87 cases')
        (folder/'results.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    dest=folder/'view.html'
    page(data,dest)
    print(dest)
    if not a.no_open:
        webbrowser.open(dest.as_uri())


if __name__=='__main__':
    main()
