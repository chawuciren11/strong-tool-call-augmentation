import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from strong_tool_call.cli import main
from strong_tool_call.io import discover
from strong_tool_call.request import build_request
from strong_tool_call.transport import endpoint, post, APIError


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append((self.path, self.headers.get('Authorization'), body))
        time.sleep(self.server.delay)
        if self.server.bad_format:
            content = '{"wrong_field":"not an expansion"}'
        else:
            content = json.dumps({'expanded_description':'I need to inspect the existing implementation before deciding how to change it.'})
        payload = json.dumps({'choices':[{'finish_reason':'stop','message':{'content':content}}],
                              'usage':{'prompt_tokens':20,'completion_tokens':10}}).encode()
        try:
            self.send_response(self.server.status)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Integration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root/'inputs'; self.input.mkdir()
        example = Path(__file__).resolve().parents[1]/'examples/demo.json'
        (self.input/'demo.json').write_bytes(example.read_bytes())
        self.server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
        self.server.daemon_threads = True
        self.server.requests=[];self.server.delay=0;self.server.status=200;self.server.bad_format=False
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f'http://127.0.0.1:{self.server.server_port}/v1'

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join();self.temp.cleanup()

    def generate(self, *extras):
        with contextlib.redirect_stdout(io.StringIO()):
            main(['generate','--input-dir',str(self.input),'--out',str(self.root/'run'),
                  '--base-url',self.base,'--model','demo','--api-key-env','TEST_AUG_API_KEY',*extras])
        return json.loads((self.root/'run/summary.json').read_text())

    def test_complete_generate_export_and_credential_not_saved(self):
        secret='test-only-not-a-real-key'
        with patch.dict(os.environ, {'TEST_AUG_API_KEY':secret}):
            result=self.generate()
        self.assertEqual(result['successes'],2)
        self.assertTrue(all(path=='/v1/chat/completions' and auth=='Bearer '+secret for path,auth,_ in self.server.requests))
        for _,_,request in self.server.requests:
            self.assertNotIn('cache_salt',request)
            self.assertNotIn('chat_template_kwargs',request)
        for p in (self.root/'run').rglob('*.json'):
            self.assertNotIn(secret,p.read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            main(['export','--run',str(self.root/'run'),'--out',str(self.root/'pairs.jsonl')])
        pairs=[json.loads(line) for line in (self.root/'pairs.jsonl').read_text().splitlines()]
        self.assertEqual(len(pairs),2)
        self.assertEqual(pairs[0]['tool_call']['arguments']['command'],'cat textlib/labels.py')
        self.assertTrue(pairs[0]['tool_result_for_review_only'])
        self.assertFalse(pairs[0]['semantic_acceptance'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['export','--run',str(self.root/'run'),'--out',str(self.root/'pairs.jsonl')])
        self.assertEqual(len(self.server.requests),2)

    def test_deadline_stops_remaining_trajectory_without_retry(self):
        self.server.delay=0.4
        result=self.generate('--request-timeout','0.08')
        self.assertEqual(result['failures'],1)
        self.assertEqual(result['skipped'],1)
        self.assertEqual(len(self.server.requests),1)
        saved=json.loads((self.root/'run/demo/step_001.result.json').read_text())
        self.assertEqual(saved['error_kind'],'timeout')

    def test_auth_failure_stops_remaining_calls(self):
        self.server.status=401
        result=self.generate()
        self.assertEqual(result['failures'],1)
        self.assertEqual(result['skipped'],1)
        self.assertEqual(len(self.server.requests),1)

    def test_bad_format_is_saved_and_next_step_continues(self):
        self.server.bad_format=True
        result=self.generate()
        self.assertEqual(result['failures'],2)
        self.assertEqual(len(self.server.requests),2)
        self.assertTrue((self.root/'run/demo/step_001.response.json').exists())

    def test_unsafe_or_invalid_input_fails_before_requests(self):
        with self.assertRaises(ValueError):discover(self.input,['../demo'])
        (self.input/'metadata.json').write_text('{}')
        with self.assertRaises(ValueError):discover(self.input,None)
        self.assertEqual(len(discover(self.input,['demo'])),1)
        self.assertEqual(len(self.server.requests),0)


class Compatibility(unittest.TestCase):
    def test_api_root_and_no_embedded_credentials(self):
        self.assertEqual(endpoint('https://example.org'),'https://example.org/v1/chat/completions')
        self.assertEqual(endpoint('https://example.org/api/v1/'),'https://example.org/api/v1/chat/completions')
        for value in ['https://user:password@example.org/v1','https://example.org/v1?key=x','file:///tmp/x']:
            with self.assertRaises(ValueError):endpoint(value)

    def test_generic_compatibility_options(self):
        path=Path(__file__).resolve().parents[1]/'examples/demo.json';row=json.loads(path.read_text())
        request=build_request(row,1,'prompt',response_format='none',seed=None)
        for key in ['cache_salt','chat_template_kwargs','response_format','seed']:
            self.assertNotIn(key,request)
        request=build_request(row,1,'prompt',response_format='json_object')
        self.assertEqual(request['response_format'],{'type':'json_object'})
