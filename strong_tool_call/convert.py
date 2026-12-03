"""Adapter for recorded bash trajectories with <|python_start|> JSON blocks."""
import hashlib
import json
import re
from .runtime import no_duplicate_keys

PATTERN=re.compile(r'<\|python_start\|>(.*?)<\|python_end\|>',re.S)


def normalize(source):
    messages=[];dropped=[];valid=0
    for index,m in enumerate(source['messages']):
        role=m['role'];content=m.get('content','')
        if role=='exit' or content.startswith('[MSWEA_TERMINATION:'):
            dropped.append({'index':index,'role':role,'reason':'terminal_control_metadata'});continue
        if role=='assistant':
            parts=[];end=0;rebuilt=[];calls=[]
            for match in PATTERN.finditer(content):
                if match.start()>end:parts.append({'type':'text','text':content[end:match.start()]})
                raw=match.group(1);parts.append({'type':'python','text':raw})
                calls.append(json.loads(raw,object_pairs_hook=no_duplicate_keys));end=match.end()
            if end<len(content):parts.append({'type':'text','text':content[end:]})
            for part in parts:
                rebuilt.append(part['text'] if part['type']=='text' else '<|python_start|>'+part['text']+'<|python_end|>')
            assert ''.join(rebuilt)==content, 'Content changed during conversion'
            actions=m.get('extra',{}).get('actions',[])
            assert len(calls)==len(actions)
            for call,action in zip(calls,actions):
                assert call['name']=='bash' and call['arguments']['command']==action['command']
            valid+=len(calls)
            messages.append({'role':'assistant','content':'','parts':parts})
        else:
            messages.append({'role':role,'content':content,'parts':None})
    row={'instance_id':source['instance_id'],'messages':messages,
         'n_toolcalls':sum(m['role']=='assistant' for m in messages),
         'traj_hash':hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
         'origin':'converted recorded evaluation trajectory; no task execution'}
    return row,{'valid_tool_calls':valid,'assistant_turns':row['n_toolcalls'],'dropped_control_messages':dropped}
