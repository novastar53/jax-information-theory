import pytest

from mackay_it.coding.prefix_codes import is_prefix_free


@pytest.mark.parametrize(
    "codebook, expected",
    [
        # Valid prefix-free codes
        ({"A": "0", "B": "10", "C": "110", "D": "111"}, True),
        ({"A": "00", "B": "01", "C": "10", "D": "11"}, True),

        # One codeword is a prefix of another
        ({"A": "0", "B": "01", "C": "10", "D": "11"}, False),

        # Duplicate codewords
        ({"A": "0", "B": "0", "C": "10"}, False),

        # Single symbol
        ({"A": "0"}, True),

        # Empty codebook
        ({}, True),

        # Prefix relationship at greater depth
        ({"A": "101", "B": "1011", "C": "0"}, False),

        # Shared prefixes without a prefix violation
        ({"A": "100", "B": "101", "C": "110"}, True),

        # Different codeword lengths
        ({"A": "0", "B": "10", "C": "110", "D": "1110", "E": "1111"}, True),

        # Empty codeword alongside another codeword
        ({"A": "", "B": "0"}, False),
    ],
)
def test_is_prefix_free(codebook, expected):
    assert is_prefix_free(codebook) == expected