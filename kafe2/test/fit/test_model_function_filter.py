import unittest

from kafe2.fit.representation.model.yaml_drepr import _parse_function


class TestModelFunctionForbiddenFilter(unittest.TestCase):
    def test_getattr_into_builtins_is_rejected(self):
        """#265: getattr() let a model function reach np.__builtins__ without
        writing '__' in the source text."""
        source = (
            "def linear_model(x, a=1.0, b=0.5):\n"
            "    getattr(np, '_' + '_builtins_' + '_')\n"
            "    return a * x + b\n"
        )
        with self.assertRaises(ValueError):
            _parse_function(source)

    def test_private_attribute_access_is_rejected(self):
        """#265: an attribute name starting with '_' is an attribute walk."""
        source = (
            "def linear_model(x, a=1.0, b=0.5):\n"
            "    _b = np._builtins\n"
            "    return a * x + b\n"
        )
        with self.assertRaises(ValueError):
            _parse_function(source)

    def test_plain_model_function_still_parses(self):
        source = "def linear_model(x, a=1.0, b=0.5):\n    return a * x + b\n"
        func = _parse_function(source)
        self.assertAlmostEqual(func(2.0, 3.0, 0.5), 6.5)
