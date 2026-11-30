"""The mapper survives the JSON shapes the AI actually returns, and matches column names despite
non-breaking / extra spaces (prod 2026-11-30: job #200 crashed on a bare-list answer; the Dental sheet's
'\\xa0Intervention Name' column was rejected)."""

from unittest import TestCase, mock

from connect_studio.engine import llm, mapper


def _table(key, cols):
    return {"key": key, "name": key, "schema": "", "rows": 3,
            "columns": [{"name": c, "type": "varchar", "family": "text"} for c in cols]}


class AiShapes(TestCase):
    def test_ai_items_shapes(self):
        m = [{"target": "a"}]
        self.assertEqual(mapper._ai_items({"matches": m}, "matches"), m)
        self.assertEqual(mapper._ai_items(m, "matches"), m)                       # bare list
        self.assertEqual(mapper._ai_items({"results": m}, "matches"), m)          # one key, other name
        self.assertEqual(mapper._ai_items({"matches": [m[0], "junk", 3]}, "matches"), m)
        self.assertEqual(mapper._ai_items(None, "matches"), [])
        self.assertEqual(mapper._ai_items("text", "matches"), [])
        self.assertEqual(mapper._ai_items(m, "unmapped", bare_list=False), [])    # a bare list is never "unmapped"

    def test_resolve_column(self):
        cols = ["\xa0Intervention Name", "Cash", "Unnamed: 3"]
        self.assertEqual(mapper._resolve_column("Intervention Name", cols), "\xa0Intervention Name")
        self.assertEqual(mapper._resolve_column("intervention  name", cols), "\xa0Intervention Name")
        self.assertEqual(mapper._resolve_column("Cash", cols), "Cash")
        self.assertEqual(mapper._resolve_column("Nope", cols), "Nope")
        self.assertIsNone(mapper._resolve_column(None, cols))

    def test_match_tables_accepts_bare_list_answer(self):
        source = {"tables": [_table("drug_stock", ["Item", "Qty", "Price"])]}
        target = {"tables": [_table("product", ["name", "quantity", "price"]), _table("supplier", ["name"])]}
        answer = [{"target": "product", "source": "drug_stock", "confidence": 0.9, "reason": "stock items"}]
        with mock.patch.object(llm, "chat_json", return_value=answer):
            pairs = mapper.match_tables(source, target, {}, use_ai=True, usage=llm.Usage(), progress=lambda **k: None)
        by = {p["target"]: p for p in pairs}
        self.assertEqual(by["product"]["source"], "drug_stock")
        self.assertEqual(by["product"]["made_by"], "ai")
        self.assertIsNone(by["supplier"]["source"])
