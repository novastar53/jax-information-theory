import pytest

from mackay_it.coding.arithmetic import arithmetic_encode_interval


@pytest.fixture
def probabilities():
    return {
        "A": 0.5,
        "B": 0.3,
        "C": 0.2,
    }


@pytest.mark.parametrize(
    "message, expected",
    [
        # Empty message
        ("", (0.0, 1.0)),

        # Single symbols
        ("A", (0.0, 0.5)),
        ("B", (0.5, 0.8)),
        ("C", (0.8, 1.0)),

        # Two-symbol messages
        ("AA", (0.0, 0.25)),
        ("AB", (0.25, 0.40)),
        ("BA", (0.5, 0.65)),
        ("BB", (0.65, 0.74)),

        # Three-symbol messages
        ("ABA", (0.25, 0.325)),
        ("ABC", (0.37, 0.40)),
        ("AAA", (0.0, 0.125)),
    ],
)
def test_arithmetic_encode_interval(probabilities, message, expected):
    lower, upper = arithmetic_encode_interval(message, probabilities)

    assert lower == pytest.approx(expected[0])
    assert upper == pytest.approx(expected[1])


def test_interval_width(probabilities):
    """Final interval width should equal the message probability."""
    message = "ABACAB"

    lower, upper = arithmetic_encode_interval(message, probabilities)

    expected_width = 1.0

    for symbol in message:
        expected_width *= probabilities[symbol]

    assert upper - lower == pytest.approx(expected_width)


def test_intervals_are_nested(probabilities):
    """Each additional symbol must refine the previous interval."""
    message = "ABCAB"

    for n in range(1, len(message)):
        parent_lower, parent_upper = arithmetic_encode_interval(
            message[:n], probabilities
        )

        child_lower, child_upper = arithmetic_encode_interval(
            message[:n + 1], probabilities
        )

        assert parent_lower <= child_lower
        assert child_upper <= parent_upper


def test_different_messages_have_disjoint_intervals(probabilities):
    """Distinct messages of the same length must have disjoint intervals."""
    messages = ["AA", "AB", "AC", "BA", "BB", "BC", "CA", "CB", "CC"]

    intervals = [
        arithmetic_encode_interval(message, probabilities)
        for message in messages
    ]

    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            lower1, upper1 = intervals[i]
            lower2, upper2 = intervals[j]

            assert upper1 <= lower2 or upper2 <= lower1


def test_uniform_distribution():
    probabilities = {
        "A": 0.5,
        "B": 0.5,
    }

    assert arithmetic_encode_interval(
        "AB", probabilities
    ) == pytest.approx((0.25, 0.5))

    assert arithmetic_encode_interval(
        "BA", probabilities
    ) == pytest.approx((0.5, 0.75))


def test_single_symbol():
    probabilities = {"A": 1.0}

    assert arithmetic_encode_interval(
        "AAAA", probabilities
    ) == pytest.approx((0.0, 1.0))


def test_invalid_symbol(probabilities):
    with pytest.raises((KeyError, ValueError)):
        arithmetic_encode_interval("ABD", probabilities)


import pytest

from mackay_it.coding.arithmetic import (
    arithmetic_encode_interval,
    arithmetic_decode,
)


@pytest.fixture
def probabilities():
    return {
        "A": 0.5,
        "B": 0.3,
        "C": 0.2,
    }


@pytest.mark.parametrize(
    "value, message_length, expected",
    [
        # Single symbols
        (0.25, 1, "A"),
        (0.65, 1, "B"),
        (0.90, 1, "C"),

        # Two-symbol messages
        (0.125, 2, "AA"),
        (0.325, 2, "AB"),
        (0.575, 2, "BA"),
        (0.695, 2, "BB"),

        # Three-symbol messages
        (0.3125, 3, "ABA"),
        (0.385, 3, "ABC"),
        (0.0625, 3, "AAA"),
    ],
)
def test_arithmetic_decode(
    probabilities,
    value,
    message_length,
    expected,
):
    assert arithmetic_decode(
        value,
        message_length,
        probabilities,
    ) == expected


def test_decode_empty_message(probabilities):
    assert arithmetic_decode(
        0.5,
        0,
        probabilities,
    ) == ""


def test_decode_single_symbol_source():
    probabilities = {"A": 1.0}

    assert arithmetic_decode(
        0.5,
        5,
        probabilities,
    ) == "AAAAA"


@pytest.mark.parametrize(
    "message",
    [
        "A",
        "B",
        "C",
        "AA",
        "AB",
        "BA",
        "ABC",
        "ABA",
        "CAB",
        "AAAA",
        "BBBB",
        "CCCC",
        "ABACAB",
        "ABCABC",
    ],
)
def test_arithmetic_round_trip(probabilities, message):
    lower, upper = arithmetic_encode_interval(
        message,
        probabilities,
    )

    # Choose the midpoint of the final interval.
    value = (lower + upper) / 2

    decoded = arithmetic_decode(
        value,
        len(message),
        probabilities,
    )

    assert decoded == message


def test_round_trip_uniform_distribution():
    probabilities = {
        "A": 0.25,
        "B": 0.25,
        "C": 0.25,
        "D": 0.25,
    }

    messages = [
        "ABCD",
        "DCBA",
        "AAAA",
        "ABCDABCD",
    ]

    for message in messages:
        lower, upper = arithmetic_encode_interval(
            message,
            probabilities,
        )

        value = (lower + upper) / 2

        assert arithmetic_decode(
            value,
            len(message),
            probabilities,
        ) == message


def test_round_trip_highly_biased_distribution():
    probabilities = {
        "A": 0.9,
        "B": 0.05,
        "C": 0.03,
        "D": 0.02,
    }

    messages = [
        "A",
        "AAAAA",
        "ABACA",
        "AAABAA",
        "ABCD",
    ]

    for message in messages:
        lower, upper = arithmetic_encode_interval(
            message,
            probabilities,
        )

        value = (lower + upper) / 2

        assert arithmetic_decode(
            value,
            len(message),
            probabilities,
        ) == message


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.0, 1.5],
)
def test_decode_invalid_value(probabilities, value):
    with pytest.raises(ValueError):
        arithmetic_decode(
            value,
            3,
            probabilities,
        )


def test_decode_invalid_message_length(probabilities):
    with pytest.raises(ValueError):
        arithmetic_decode(
            0.5,
            -1,
            probabilities,
        )