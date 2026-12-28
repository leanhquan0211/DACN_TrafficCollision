import unittest
from unittest.mock import MagicMock,patch
from scripts.maintenance.inspect_so_tad_probe import checked_range


class BoundedSourceProbe(unittest.TestCase):
    def response(self,status,content_range,body):
        response=MagicMock();response.status=status
        response.headers={'Content-Range':content_range}
        response.read.return_value=body
        response.__enter__.return_value=response
        return response

    def test_exact_partial_response_debits_payload_budget(self):
        response=self.response(206,'bytes 10-12/100',b'abc');budget=[3]
        with patch('urllib.request.urlopen',return_value=response):
            self.assertEqual(checked_range('https://example.invalid/a',10,12,budget),b'abc')
        self.assertEqual(budget,[0]);response.read.assert_called_once_with(4)

    def test_full_archive_response_is_rejected_before_body_read(self):
        response=self.response(200,'',b'huge')
        with patch('urllib.request.urlopen',return_value=response):
            with self.assertRaisesRegex(ValueError,'exact bounded Range'):
                checked_range('https://example.invalid/a',10,12,[3])
        response.read.assert_not_called()

    def test_cached_wrong_offset_and_truncated_payload_are_rejected(self):
        for content_range,body in [('bytes 0-2/100',b'abc'),('bytes 10-12/100',b'ab')]:
            with self.subTest(content_range=content_range,body=body):
                with patch('urllib.request.urlopen',return_value=self.response(206,content_range,body)):
                    with self.assertRaises(ValueError):
                        checked_range('https://example.invalid/a',10,12,[3])

    def test_budget_failure_makes_no_network_request(self):
        with patch('urllib.request.urlopen') as request:
            with self.assertRaisesRegex(ValueError,'budget'):
                checked_range('https://example.invalid/a',10,12,[2])
            request.assert_not_called()


if __name__=='__main__':unittest.main()
