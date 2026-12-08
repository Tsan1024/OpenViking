"""Regression checks for service errors and auditable resume behavior."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from threading import Event
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import parse


class ParseTests(unittest.TestCase):
    def test_unsupported_output_stops_new_submissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'inputs.jsonl'
            manifest.write_text(''.join(json.dumps({'image': f'{i}.png', 'file_url': f'https://example.org/{i}.png'})+'\n' for i in range(20)))
            out = root / 'out'
            with patch.dict(os.environ, {'UNDERSTANDING_API_KEY': 'test-secret'}), patch.object(sys, 'argv', ['parse.py', str(manifest), str(out), '--concurrency', '1']), patch.object(parse, 'request_json', side_effect=parse.ApiError(400, None, 'unsupported_feature', 0)) as request:
                self.assertEqual(parse.main(), 1)
                self.assertEqual(request.call_count, 1)
            log = (out / '.events.jsonl').read_text()
            self.assertIn('unsupported_feature', log)
            self.assertNotIn('test-secret', log)
            self.assertNotIn('https://example.org', log)

    def test_failed_task_is_recorded_before_resubmission(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / '.tasks').mkdir()
            responses = [{'id': 'task-1'}, {'status': 'failed'}]
            with patch.object(parse, 'request_json', side_effect=responses):
                with self.assertRaisesRegex(ValueError, 'task-1 ended with failed'):
                    parse.parse_page('page.png', 'https://example.org/page.png', out, 'test', Event())
            self.assertFalse((out / '.tasks/page.png.json').exists())
            records = [json.loads(x) for x in (out / '.events.jsonl').read_text().splitlines()]
            self.assertTrue(any(r['event']=='terminal_failure' and r['task_id']=='task-1' for r in records))

    def test_only_explicit_rate_limits_are_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate = Mock()
            with patch.object(parse, 'request_json', side_effect=[parse.ApiError(429, None, 'QuotaExceeded', 7), {'id':'accepted'}]) as request:
                result = parse.submit_page(parse.BASE, 'test', {}, Path(tmp), 'page.png', Event(), gate)
                self.assertEqual(result['id'], 'accepted')
                self.assertEqual(request.call_count, 2)
                gate.defer.assert_called_once_with(7)
            for failure in [TimeoutError(), parse.ApiError(500, None, None, 0), parse.ApiError(429, 'daily', 'QuotaExceeded', 0)]:
                with patch.object(parse, 'request_json', side_effect=failure) as request:
                    with self.assertRaises(type(failure)):
                        parse.submit_page(parse.BASE, 'test', {}, Path(tmp), 'page.png', Event(), gate)
                    self.assertEqual(request.call_count, 1)

    def test_failed_task_auto_recovers_and_retains_both_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / '.tasks').mkdir()
            responses = [{'id': 'old'}, {'status': 'failed'}, {'id': 'new'},
                         {'status': 'completed', 'output': [{'content': [
                             {'type': 'md', 'text': 'https://example.org/result.md'}]}]}]
            interrupted = Mock()
            interrupted.is_set.return_value = False
            interrupted.wait.return_value = False
            with patch.object(parse, 'request_json', side_effect=responses), patch.object(parse, 'download', return_value=b'ok'):
                state = parse.parse_with_recovery('page.png', 'https://example.org/page.png', out, 'test', interrupted, Mock(), 2)
                parse.download_page('page.png', state, out, 'test', interrupted)
            events = [json.loads(line) for line in (out / '.events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['event'] == 'terminal_failure' and e['task_id'] == 'old' for e in events))
            self.assertTrue(any(e['event'] == 'completed' and e['task_id'] == 'new' for e in events))

    def test_recovery_is_bounded_and_excludes_ambiguous_errors(self):
        interrupted = Mock()
        interrupted.wait.return_value = False
        with tempfile.TemporaryDirectory() as tmp:
            for failure, calls in [(parse.FailedTask('failed'), 3), (TimeoutError(), 1), (ValueError('cancelled'), 1)]:
                with patch.object(parse, 'parse_page', side_effect=failure) as page:
                    with self.assertRaises(type(failure)):
                        parse.parse_with_recovery('page.png', 'https://example.org/page.png', Path(tmp), 'test', interrupted, Mock(), 2)
                    self.assertEqual(page.call_count, calls)

    def test_completed_result_resumes_without_api_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / '.tasks').mkdir()
            with patch.object(parse, 'request_json', side_effect=[{'id':'task-2'}, {'status':'completed','output':[{'content':[{'type':'md','text':'https://example.org/result.md'}]}]}]), patch.object(parse, 'download', return_value=b'# Result\n'):
                state = parse.parse_page('page.png','https://example.org/page.png',out,'test',Event())
                parse.download_page('page.png',state,out,'test',Event())
            with patch.object(parse, 'request_json') as request:
                parse.parse_page('page.png','https://example.org/page.png',out,'test',Event())
                request.assert_not_called()
            events=[json.loads(x)['event'] for x in (out/'.events.jsonl').read_text().splitlines()]
            self.assertIn('completed',events)
            self.assertEqual(events[-1],'skipped')

    def test_failed_download_resumes_without_parsing_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / '.tasks').mkdir()
            replies = [{'id': 'kept'}, {'status': 'completed', 'output': [
                {'content': [{'type': 'md', 'text': 'https://example.org/result.md'}]}]}]
            with patch.object(parse, 'request_json', side_effect=replies):
                state = parse.parse_page('page.png', 'https://example.org/page.png', out, 'test', Event())
            self.assertFalse((out / 'page.md').exists())
            with patch.object(parse, 'download', side_effect=TimeoutError()):
                with self.assertRaises(TimeoutError):
                    parse.download_page('page.png', state, out, 'test', Event())
            with patch.object(parse, 'request_json') as request, patch.object(parse, 'download', return_value=b'ok'):
                state = parse.parse_page('page.png', 'https://example.org/page.png', out, 'test', Event())
                parse.download_page('page.png', state, out, 'test', Event())
                request.assert_not_called()
            self.assertEqual((out / 'page.md').read_bytes(), b'ok')
            self.assertEqual(json.loads((out / '.tasks/page.png.json').read_text())['id'], 'kept')

    def test_slow_download_does_not_hold_parsing_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'input.txt'
            manifest.write_text('https://example.org/one.png\nhttps://example.org/two.png\n')
            second_submitted = Event()
            def request(url, key, timeout, payload=None):
                if payload:
                    name = payload['input'][0]['content'][0]['file_url'].split('/')[-1]
                    if name == 'two.png':
                        second_submitted.set()
                    return {'id': name}
                return {'status': 'completed', 'output': [{'content': [
                    {'type': 'md', 'text': 'https://example.org/result.md'}]}]}
            def slow_download(url):
                self.assertTrue(second_submitted.wait(3), 'download held the only parsing slot')
                return b'ok'
            with patch.dict(os.environ, {'UNDERSTANDING_API_KEY': 'test'}), patch.object(sys, 'argv',
                    ['parse.py', str(manifest), str(root / 'out'), '--concurrency', '1', '--submit-interval', '0']), \
                    patch.object(parse, 'request_json', side_effect=request), patch.object(parse, 'download', side_effect=slow_download):
                self.assertEqual(parse.main(), 0)
            self.assertEqual(len(list((root / 'out').glob('*.md'))), 2)

    def test_expired_link_refreshes_same_task_only(self):
        from urllib.error import HTTPError
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / '.tasks').mkdir()
            state = {'id': 'original', 'base': parse.BASE, 'markdown_url': 'https://example.org/expired'}
            body = {'status': 'completed', 'output': [{'content': [
                {'type': 'md', 'text': 'https://example.org/fresh'}]}]}
            with patch.object(parse, 'download', side_effect=[HTTPError(state['markdown_url'], 403, 'expired', {}, None), b'ok']), \
                    patch.object(parse, 'request_json', return_value=body) as request:
                parse.download_page('page.png', state, out, 'test', Event())
                request.assert_called_once_with(parse.result_url(parse.BASE, 'original'), 'test', 30)
            self.assertEqual(state['id'], 'original')


if __name__ == '__main__':
    unittest.main()
