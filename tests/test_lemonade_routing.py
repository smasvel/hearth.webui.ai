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


class CanonicalModelIdTests(unittest.TestCase):
    CATALOG = [
        {"id": "synthetic-minds-Inkling-2-Mini-Astral-GGUF",
         "checkpoints": {"main": "synthetic-minds/Inkling-2-Mini-Astral-GGUF:Inkling-2-Mini-Astral-Q-Q4_K_M.gguf"}},
        {"id": "other-model", "checkpoints": {"main": "owner/Other-GGUF:Q4.gguf"}},
    ]

    def _canonical(self, query):
        with patch.object(lemonade, "catalog_ids_or_raise_entries", return_value=self.CATALOG):
            return lemonade.canonical_model_id(query)

    def test_repo_name_maps_to_lemonade_slug(self):
        self.assertEqual(self._canonical("synthetic-minds/Inkling-2-Mini-Astral-GGUF"),
                         "synthetic-minds-Inkling-2-Mini-Astral-GGUF")

    def test_repo_with_variant_maps_to_lemonade_slug(self):
        self.assertEqual(self._canonical("synthetic-minds/Inkling-2-Mini-Astral-GGUF:Q4_K_M"),
                         "synthetic-minds-Inkling-2-Mini-Astral-GGUF")

    def test_existing_lemonade_id_is_kept(self):
        self.assertEqual(self._canonical("other-model"), "other-model")

    def test_unknown_model_is_returned_unchanged(self):
        self.assertEqual(self._canonical("nobody/Unknown-GGUF"), "nobody/Unknown-GGUF")

    def test_lemonade_down_returns_the_query(self):
        with patch.object(lemonade, "catalog_ids_or_raise_entries",
                          side_effect=lemonade.LemonadeError("down")):
            self.assertEqual(lemonade.canonical_model_id("synthetic-minds/Inkling-2-Mini-Astral-GGUF"),
                             "synthetic-minds/Inkling-2-Mini-Astral-GGUF")
