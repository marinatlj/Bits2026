"""Synthetic checks of report traceability. Run from repo root with python -m unittest tools.test_report."""
import unittest
from muscledecode import explainability as ex
from muscledecode.example import example


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.r = example()
        self.r.pop("fat")
        self.r["profiles"] = ex.build_profiles(self.r)

    def test_traceability(self):
        html = ex.report(self.r)
        self.assertIn("Conclusión diagnóstica pendiente", html)
        self.assertNotIn("md-fat", html)
        self.assertIn("Primera interrupción", html)
        self.assertEqual(ex.audit(self.r, html)[:3], (0, 0, 0))
        self.assertEqual(ex.audit(self.r, html.replace("data-finding=", "other=", 1))[0], 1)
        self.assertGreater(ex.audit(self.r, html.replace('data-slice="', 'data-slice="999', 1))[2], 0)

    def test_continuity(self):
        r = self.r
        v = r["volume"]
        v.meta["gap_after"] = [k == 11 for k in range(v.n_slices)]
        v.meta["spacing_to_next_mm"] = [12]*v.n_slices
        pts = r["profiles"][1]
        for k in pts:
            if k >= 12:
                pts[k]["center"][0] += 500
        self.assertNotIn("500.0 mm", ex._continuity(r, 1))
        html = ex.evidence(r, 1, 10)
        self.assertIn("Salto de adquisición", html)
        self.assertIn("Cortes intermedios sin detección", html)
        self.assertIn("Comparación bilateral no disponible", html)
        self.assertIn("En el mismo corte", ex.evidence(r, 1, 12))

    def test_flat_slice(self):
        self.r["volume"].data[5] = 0
        self.assertIn("Cortes sin contraste", ex.report(self.r))
