"""Files connector: spreadsheets with a letterhead / title block above the table (prod 2026-11-30:
Inaya_Afia_Drug_Stock_2025.xlsx — 3 title rows + a blank row, header on row 5, prices as text)."""

import tempfile
from pathlib import Path
from unittest import TestCase

from connect_studio.engine import connectors, rules


def _xlsx(path: Path, rows):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Drug Prices"
    for r in rows:
        ws.append(list(r))
    wb.save(path)
    return path


LETTERHEAD = [
    ["INAYA AFIA NURSING AND MATERNITY HOME"],
    ["P.O. Box 128-50105, Bukura"],
    ["Drug Price Tags 2025"],
    [],
    ["No.", "Item", "Cost per Unit", "Insurance"],
    [1, "AL Tabs 24s", "120 - Buyer / 150 - Treated", "200"],
    [2, "Albendazole 400mg", "50", "200"],
    [3, "Ascard 75mg", "15 per tab", "300 dosage"],
    [],
    [4, "Gacet 125mg Pessaries", "200", None],
]


class HeaderDetection(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def conn(self, *files, **cfg):
        return connectors.create("files", cfg, files=list(files), workdir=self.tmp / "w")

    def rows(self, c):
        (stream,) = c.streams()
        return [r for b in c.iter_rows(stream) for r in b]

    def test_xlsx_letterhead_skipped(self):
        c = self.conn(_xlsx(self.tmp / "abcd1234_Inaya_Afia_Drug_Stock_2025.xlsx", LETTERHEAD))
        rows = self.rows(c)
        self.assertEqual(list(rows[0]), ["No.", "Item", "Cost per Unit", "Insurance"])
        self.assertEqual(len(rows), 4)                                   # blank row dropped
        self.assertEqual(rows[0]["Item"], "AL Tabs 24s")
        self.assertIsNone(rows[3]["Insurance"])

    def test_header_row_override(self):
        c = self.conn(_xlsx(self.tmp / "x.xlsx", LETTERHEAD), header_row=5)
        self.assertEqual(self.rows(c)[1]["Item"], "Albendazole 400mg")

    def test_plain_sheet_unchanged(self):
        c = self.conn(_xlsx(self.tmp / "plain.xlsx", [["id", "name"], [1, "a"], [2, "b"]]))
        rows = self.rows(c)
        self.assertEqual(rows, [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])

    def test_csv_letterhead_and_nbsp_header(self):
        p = self.tmp / "stock.csv"
        p.write_text("CLINIC NAME\nPrice list\n\n\xa0Item,Price\nPanadol,15 per tab\nORS,50\n", encoding="utf-8")
        rows = self.rows(self.conn(p))
        self.assertEqual(list(rows[0]), ["Item", "Price"])
        self.assertEqual([r["Item"] for r in rows], ["Panadol", "ORS"])

    def test_clean_header(self):
        self.assertEqual(connectors._clean_header(["\xa0Intervention  Name", None, "Price", "Price", 2024.0]),
                         ["Intervention Name", "column_2", "Price", "Price_2", "2024"])


class NumberStep(TestCase):
    def test_first_number(self):
        f = rules.first_number
        self.assertEqual(f("15 per tab"), "15")
        self.assertEqual(f("120 - Buyer / 150 - Treated"), "120")
        self.assertEqual(f("KES 1,300.50"), "1300.50")
        self.assertIsNone(f("Not Covered"))

    def test_worked_out_number_step(self):
        field = {"kind": "worked out", "rule": {"steps": [{"op": "number"}]}, "transform": ""}
        self.assertEqual(rules.apply(field, "300 dosage"), "300")
        divided = {"kind": "one column divided", "rule": {"part": 2, "delimiter": "/"}, "transform": "number"}
        self.assertEqual(rules.apply(divided, "120 - Buyer / 150 - Treated"), "150")
