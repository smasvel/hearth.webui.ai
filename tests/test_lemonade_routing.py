"""Lemonade models must never fall through to LM Studio.

Live report: a Lemonade download (synthetic-minds-Inkling-2-Mini-Astral-GGUF) reached
the LM Studio load path. list_models() returns [] on any network error, so the
"Lemonade unreachable" guard never fired and the request fell through.
"""
import unittest
from unittest.mock import Mock, patch

import requests

from hearth.backends import lemonade_client as lemonade


class CatalogIdsOrRaiseTests(unittest.TestCase):
    def test_returns_catalog_ids_when_lemonade_answers(self):
        resp = Mock()
        resp.json.return_value = {"data": [{"id": "synthetic-minds-Inkling-2-Mini-Astral-GGUF"},
                                           {"id": "other"}]}
        with patch.object(lemonade.requests, "get", return_value=resp):
            ids = lemonade.catalog_ids_or_raise()
        self.assertIn("synthetic-minds-Inkling-2-Mini-Astral-GGUF", ids)

    def test_raises_when_lemonade_is_unreachable(self):
        with patch.object(lemonade.requests, "get",
                          side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(lemonade.LemonadeError):
                lemonade.catalog_ids_or_raise()

    def test_raises_on_timeout_instead_of_an_empty_catalog(self):
        with patch.object(lemonade.requests, "get",
                          side_effect=requests.Timeout("busy")):
            with self.assertRaises(lemonade.LemonadeError):
                lemonade.catalog_ids_or_raise()


if __name__ == "__main__":
    unittest.main()
