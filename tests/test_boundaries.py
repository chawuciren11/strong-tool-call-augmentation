import copy
import json
import unittest
from strong_tool_call.request import build_request as _build_request, validate
from functools import partial
build_request = partial(_build_request, backend="inkling")
from strong_tool_call.runtime import extract_events, classify


def assistant(command):
    return {'role':'assistant', 'parts':[{'type':'text','text':'This is an unverified hypothesis.'},
        {'type':'python','text':json.dumps({'name':'bash','arguments':{'command':command}})}]}


class TestDirectGeneration(unittest.TestCase):
    def setUp(self):
        self.row={'messages':[{'role':'user','content':'Fix a task.'}, assistant('inspect_first'),
            {'role':'tool','content':'PRIOR_OBSERVATION <returncode>0</returncode>'}, assistant('inspect_current'),
            {'role':'tool','content':'SECRET_CURRENT_RESULT <returncode>0</returncode>'}, assistant('SECRET_FUTURE_ACTION')]}

    def test_current_result_and_future_never_in_prompt(self):
        req=build_request(self.row,2,'system prompt')
        text=json.dumps(req)
        self.assertIn('PRIOR_OBSERVATION',text)
        self.assertIn('inspect_current',text)
        self.assertNotIn('SECRET_',text)
        changed=copy.deepcopy(self.row);changed['messages'][4:]=[{'role':'tool','content':'different future'}]
        self.assertEqual(req,build_request(changed,2,'system prompt'))

    def evidence(self, row, step):
        content = build_request(row, step, 'system prompt')['messages'][1]['content']
        return json.JSONDecoder().raw_decode(content.split('\n', 1)[1])[0]

    def test_pending_turn_is_separate_from_history(self):
        self.row['messages'][3]['parts'][0]['text'] = 'PENDING_REASONING'
        evidence = self.evidence(self.row, 2)
        self.assertEqual(evidence['completed_history'], self.row['messages'][:3])
        self.assertNotIn('inspect_current', json.dumps(evidence['completed_history']))
        self.assertNotIn('PENDING_REASONING', json.dumps(evidence['completed_history']))
        self.assertEqual(evidence['pending_action_context']['original_agent_reasoning_unverified'], ['PENDING_REASONING'])
        self.assertEqual(evidence['pending_action']['status'], 'not_executed')
        self.assertEqual(evidence['pending_action_context']['status'], 'not_executed')
        self.assertEqual(evidence['pending_action']['tool_call']['arguments']['command'], 'inspect_current')
        self.assertEqual(json.dumps(evidence).count('inspect_current'), 1)

    def test_first_action_has_no_invented_execution_history(self):
        evidence = self.evidence(self.row, 1)
        self.assertEqual(evidence['completed_history'], [self.row['messages'][0]])
        self.assertEqual(evidence['pending_action']['step'], 1)

    def test_repeated_command_preserves_only_earlier_observation(self):
        row = copy.deepcopy(self.row)
        row['messages'][3] = assistant('inspect_first')
        evidence = self.evidence(row, 2)
        self.assertIn('inspect_first', json.dumps(evidence['completed_history']))
        self.assertIn('PRIOR_OBSERVATION', json.dumps(evidence['completed_history']))
        self.assertEqual(evidence['pending_action']['tool_call']['arguments']['command'], 'inspect_first')
        self.assertNotIn('SECRET_', json.dumps(evidence))

    def test_no_short_description_required_or_read(self):
        req=build_request(self.row,1,'system prompt')
        changed=copy.deepcopy(self.row);changed['shorts']='POISON_SHORT';changed['patch']='POISON_PATCH'
        self.assertEqual(req,build_request(changed,1,'system prompt'))
        self.assertNotIn('PRIOR_OBSERVATION',json.dumps(req))

    def test_inkling_transport_and_salt_limits(self):
        a=build_request(self.row,1,'system prompt',salt='long/trajectory@identifier'*20)
        b=build_request(self.row,2,'system prompt',salt='long/trajectory@identifier'*20)
        c=build_request(self.row,1,'system prompt',salt='another trajectory')
        self.assertLessEqual(len(a['cache_salt']),128)
        self.assertRegex(a['cache_salt'],r'^[0-9a-f]{64}$')
        self.assertEqual(a['cache_salt'],b['cache_salt'])
        self.assertNotEqual(a['cache_salt'],c['cache_salt'])
        self.assertEqual(a['messages'][-1],{'role':'assistant','content':''})
        self.assertTrue(a['continue_final_message'])
        self.assertFalse(a['add_generation_prompt'])
        self.assertEqual(a['reasoning_effort'],'none')

    def test_backends_share_evidence_and_budget(self):
        a=build_request(self.row,2,'system prompt',backend='qwen',model='qwen')
        b=build_request(self.row,2,'system prompt',backend='inkling',model='inkling')
        self.assertEqual(a['messages'],b['messages'][:-1])
        self.assertEqual(a['max_tokens'],8192)
        self.assertEqual(a['max_tokens'],b['max_tokens'])
        self.assertFalse(a['chat_template_kwargs']['enable_thinking'])
        self.assertNotIn('continue_final_message',a)

    def test_failure_selection(self):
        row=copy.deepcopy(self.row);row['messages'][2]['content']='FAILED test <returncode>1</returncode>'
        decision=classify(extract_events(row)[0])
        self.assertFalse(decision['eligible']);self.assertIn('nonzero_returncode',decision['reasons'])

    def test_output_preserves_paragraphs_and_rejects_invalid_structure(self):
        def response(text,finish='stop'):
            return {'choices':[{'finish_reason':finish,'message':{'content':text}}]}
        self.assertEqual(validate(response('{"expanded_description":"One paragraph."}')),'One paragraph.')
        paragraphs="We have inspected the relevant code.\n\nLet's check the remaining caller."
        self.assertEqual(validate(response(json.dumps({'expanded_description':paragraphs}))),paragraphs)
        for r in [response('{"expanded_description":"a"}','length'),
                  response(json.dumps({'expanded_description':'a\nb'})),
                  response(json.dumps({'expanded_description':'a\n\n\nb'})),
                  response(json.dumps({'expanded_description':'a\n\n- list item'})),
                  response('{"expanded_description":"a","expanded_description":"b"}')]:
            with self.assertRaises(ValueError):validate(r)


if __name__=='__main__':unittest.main()
