import unittest

from research.scripts.validate_kb import StdlibDraft202012Validator as Validator


class NumericValidation(unittest.TestCase):
    def test_numbers_do_not_match_boolean_constants_or_choices(self):
        for schema in ({"const": True}, {"enum": [True]}):
            self.assertTrue(Validator(schema).iter_errors(1))
            self.assertFalse(Validator(schema).iter_errors(True))
        self.assertTrue(Validator({"enum": [{"values": [0]}]}).iter_errors({"values": [False]}))

    def test_integer_and_unique_items_use_numeric_equality(self):
        integer = Validator({"type": "integer"})
        self.assertFalse(integer.iter_errors(2025.0))
        self.assertTrue(integer.iter_errors(2025.5))
        self.assertTrue(integer.iter_errors(True))
        unique = Validator({"uniqueItems": True})
        self.assertTrue(unique.iter_errors([2, 2.0]))
        self.assertFalse(unique.iter_errors([True, 1, 10**400]))
