import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from main import app, get_client


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        app.dependency_overrides[get_client] = lambda: self.llm
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def extract(self, message, findings):
        self.llm.responses.parse.return_value = SimpleNamespace(
            status="completed", output_parsed={"findings": findings}
        )
        return self.client.post("/extract", json={"message": message})

    def test_escalation_rules(self):
        for sign in ("cloudy_eye", "unable_to_stand", "froth_nose_mouth", "ticks"):
            for value in ("yes", "no", "not_sure"):
                with self.subTest(sign=sign, value=value):
                    message = "Farmer's exact words."
                    finding = {"sign_id": sign, "value": value, "quote": message}
                    response = self.extract(message, [finding])
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["findings"], [finding])
                    expected = sign != "ticks" and value != "no"
                    self.assertEqual(response.json()["escalate"], expected)

    def test_no_findings(self):
        response = self.extract("Please call me.", [])
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["escalate"])

    def test_rejects_bad_model_output(self):
        for sign, quote in (("invented_sign", "ticks"), ("ticks", "invented quote")):
            response = self.extract("I see ticks.", [
                {"sign_id": sign, "value": "yes", "quote": quote}
            ])
            self.assertEqual(response.status_code, 502)

    def test_blank_message(self):
        response = self.client.post("/extract", json={"message": "  "})
        self.assertEqual(response.status_code, 422)
        self.llm.responses.parse.assert_not_called()
