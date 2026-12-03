import unittest
from strong_tool_call.convert import normalize
from strong_tool_call.request import build_request


class TestEvalAdapter(unittest.TestCase):
    def test_preserves_content_without_transport_or_final_outcome(self):
        content='We should inspect.\n<|python_start|>{"name":"bash","arguments":{"command":"ls -la /testbed"}}<|python_end|>'
        raw={'instance_id':'case','info':{'grading':'SECRET_FINAL'},'messages':[
            {'role':'user','content':'Task'},
            {'role':'assistant','content':content,'extra':{'actions':[{'command':'ls -la /testbed'}],'response':'SECRET_TRANSPORT'}},
            {'role':'user','content':'SECRET_CURRENT_RETURN <returncode>0</returncode>'},
            {'role':'user','content':'[MSWEA_TERMINATION:step_limit]'},
            {'role':'exit','content':'','extra':{'submission':'SECRET_PATCH'}}]}
        row,meta=normalize(raw)
        self.assertEqual(meta['valid_tool_calls'],1)
        self.assertEqual(len(meta['dropped_control_messages']),2)
        self.assertEqual(len(row['messages']),3)
        request=build_request(row,1,'prompt')
        self.assertNotIn('SECRET_',str(request))
        self.assertEqual(row['messages'][1]['parts'][0]['text'],'We should inspect.\n')

    def test_keeps_malformed_turn_as_history(self):
        row,meta=normalize({'instance_id':'case','messages':[{'role':'user','content':'Task'},
            {'role':'assistant','content':'Invalid tool syntax','extra':{'actions':[]}},
            {'role':'user','content':'Please provide valid tool syntax'}]})
        self.assertEqual(row['n_toolcalls'],1)
        self.assertEqual(meta['valid_tool_calls'],0)
        self.assertEqual(row['messages'][1]['parts'],[{'type':'text','text':'Invalid tool syntax'}])


if __name__=='__main__':unittest.main()
