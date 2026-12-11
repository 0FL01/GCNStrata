"""CPU evidence-retention boundaries; no model or service execution."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('observed_vision', HERE / 'vision_observed_probe.py')
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
sys.path.insert(0, str(HERE.parents[1] / 'tools/agentops'))
import protocol


def answer(text, finish='stop', calls=None):
    return {'message': {'role': 'assistant', 'content': text, 'tool_calls': calls}, 'finish_reason': finish}


class ObservedVisionTests(unittest.TestCase):
    def test_original_color_boundaries(self):
        for response, expected in [(answer('red'), True), (answer('RED.', 'length'), True),
                                   (answer('red and blue'), False), (answer('not red'), False),
                                   (answer('not a red image'), False), (answer('blue'), False),
                                   (answer('red', 'tool_calls'), False), (answer(None), False),
                                   (answer('red', calls=[{'id': 'x'}]), False)]:
            with self.subTest(response=response):
                self.assertEqual(bool(V.color_predicate(response)), expected)

    def test_bad_answer_is_saved_before_semantic_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            response = answer('blue', 'length')
            wire = b'data: {"answer":"blue"}\n\n'
            fake = types.SimpleNamespace(encoded=lambda x: json.dumps(x, sort_keys=True).encode())
            calls = []
            def original(lines, clock):
                self.assertEqual(b''.join(lines), wire)
                return response
            fake.parse_sse = original
            def metrics(client):
                calls.append('metrics')
                if len(calls) == 2:
                    self.assertEqual(json.loads((out / 'response.private.json').read_text()), response)
                    self.assertEqual((out / 'response.sse').read_bytes(), wire)
                return {'idle': True}
            fake.idle_metrics = metrics
            fake.observe_turn = lambda *a: {'history': {'ram_blobs': 0, 'file_blobs': 0}}
            class Client:
                def completion(self, body, timeout):
                    self_timeout = timeout
                    if self_timeout != 600:
                        raise AssertionError('Timeout changed')
                    return fake.parse_sse(iter([wire]), lambda: 0.0)
            result = V.observed_request(fake, Client(), {'fixture': 'cpu'}, out)
            self.assertEqual(result['status'], 'FAIL')
            self.assertIs(fake.parse_sse, original)
            self.assertFalse(result['original_color_predicate_passed'])

    def test_exact_parser_gets_exact_bytes_and_partial_errors_are_saved(self):
        wire = (b'data: {"choices":[{"index":0,"delta":{"content":"red"},"finish_reason":null}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: [DONE]\n\n')
        original = protocol.parse_sse
        class Client:
            def completion(self, body, timeout):
                return protocol.parse_sse(iter(wire.splitlines(keepends=True)), lambda: 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            got = V.captured_completion(protocol, Client(), {}, out)
            expected = original(iter(wire.splitlines(keepends=True)), lambda: 0.0)
            self.assertEqual(got, expected)
            self.assertEqual((out / 'response.sse').read_bytes(), wire)
            self.assertIs(protocol.parse_sse, original)
        partial = b'data: {"error":"incomplete"}\n\n'
        class BadClient:
            def completion(self, body, timeout):
                return protocol.parse_sse(iter(partial.splitlines(keepends=True)), lambda: 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                V.captured_completion(protocol, BadClient(), {}, out)
            self.assertEqual((out / 'response.sse').read_bytes(), partial)
            self.assertFalse((out / 'response.private.json').exists())
            self.assertIs(protocol.parse_sse, original)

    def test_evidence_cannot_overwrite_an_old_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'evidence.json'
            V.write_json(path, {'first': True})
            with self.assertRaises(FileExistsError):
                V.write_json(path, {'first': False})
            self.assertEqual(json.loads(path.read_text()), {'first': True})


if __name__ == '__main__':
    unittest.main()
