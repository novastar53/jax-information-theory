import pytest

from mackay_it.coding.huffman import build_huffman_tree


def get_leaf_depths(tree, depth=0):
    """Return a dictionary mapping symbols to their tree depths."""
    if isinstance(tree, str):
        return {tree: depth}

    depths = {}
    depths.update(get_leaf_depths(tree["left"], depth + 1))
    depths.update(get_leaf_depths(tree["right"], depth + 1))
    return depths


def test_huffman_tree_depths():
    probabilities = {
        "A": 0.5,
        "B": 0.25,
        "C": 0.125,
        "D": 0.125,
    }

    tree = build_huffman_tree(probabilities)
    depths = get_leaf_depths(tree)

    assert depths == {
        "A": 1,
        "B": 2,
        "C": 3,
        "D": 3,
    }


def test_two_symbols():
    probabilities = {
        "A": 0.7,
        "B": 0.3,
    }

    tree = build_huffman_tree(probabilities)
    depths = get_leaf_depths(tree)

    assert depths == {"A": 1, "B": 1}


def test_equal_probabilities():
    probabilities = {
        "A": 0.25,
        "B": 0.25,
        "C": 0.25,
        "D": 0.25,
    }

    tree = build_huffman_tree(probabilities)
    depths = get_leaf_depths(tree)

    assert set(depths.values()) == {2}
    assert set(depths) == set(probabilities)


def test_expected_code_length():
    probabilities = {
        "A": 0.5,
        "B": 0.25,
        "C": 0.125,
        "D": 0.125,
    }

    tree = build_huffman_tree(probabilities)
    depths = get_leaf_depths(tree)

    expected_length = sum(
        probabilities[symbol] * depth
        for symbol, depth in depths.items()
    )

    assert expected_length == pytest.approx(1.75)


@pytest.mark.parametrize(
    "probabilities",
    [
        {"A": 0.6, "B": 0.3, "C": 0.1},
        {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1},
        {"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.2, "E": 0.2},
    ],
)
def test_all_symbols_preserved(probabilities):
    tree = build_huffman_tree(probabilities)
    depths = get_leaf_depths(tree)

    assert set(depths.keys()) == set(probabilities)


def test_single_symbol():
    tree = build_huffman_tree({"A": 1.0})

    assert tree == "A"


def test_empty_probabilities():
    with pytest.raises(ValueError):
        build_huffman_tree({})


from mackay_it.coding.huffman import (
    build_huffman_tree,
    generate_codebook,
)
from mackay_it.coding.prefix_codes import is_prefix_free


def test_generate_codebook():
    probabilities = {
        "A": 0.5,
        "B": 0.25,
        "C": 0.125,
        "D": 0.125,
    }

    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    assert set(codebook) == set(probabilities)

    assert {symbol: len(code) for symbol, code in codebook.items()} == {
        "A": 1,
        "B": 2,
        "C": 3,
        "D": 3,
    }


def test_generated_codebook_is_prefix_free():
    probabilities = {
        "A": 0.4,
        "B": 0.3,
        "C": 0.2,
        "D": 0.1,
    }

    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    assert is_prefix_free(codebook)


def test_average_code_length():
    probabilities = {
        "A": 0.5,
        "B": 0.25,
        "C": 0.125,
        "D": 0.125,
    }

    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    average_length = sum(
        probabilities[symbol] * len(code)
        for symbol, code in codebook.items()
    )

    assert average_length == pytest.approx(1.75)


def test_equal_probabilities_codebook():
    probabilities = {
        "A": 0.25,
        "B": 0.25,
        "C": 0.25,
        "D": 0.25,
    }

    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    assert set(codebook) == set(probabilities)
    assert all(len(code) == 2 for code in codebook.values())
    assert is_prefix_free(codebook)


def test_two_symbol_codebook():
    probabilities = {
        "A": 0.7,
        "B": 0.3,
    }

    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    assert set(codebook.values()) == {"0", "1"}
    assert is_prefix_free(codebook)


def test_single_symbol_codebook():
    tree = build_huffman_tree({"A": 1.0})
    codebook = generate_codebook(tree)

    assert codebook == {"A": "0"}


def test_codewords_match_tree_paths():
    tree = {
        "left": "A",
        "right": {
            "left": "B",
            "right": {
                "left": "C",
                "right": "D",
            },
        },
    }

    codebook = generate_codebook(tree)

    assert codebook == {
        "A": "0",
        "B": "10",
        "C": "110",
        "D": "111",
    }



from mackay_it.coding.huffman import (
    build_huffman_tree,
    generate_codebook,
    huffman_encode,
    huffman_decode,
)


@pytest.mark.parametrize(
    "probabilities, message",
    [
        # Standard distribution
        (
            {"A": 0.5, "B": 0.25, "C": 0.125, "D": 0.125},
            "ABACAD",
        ),

        # Two symbols
        (
            {"A": 0.7, "B": 0.3},
            "AABABBBA",
        ),

        # Equal probabilities
        (
            {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
            "ABCDDCBA",
        ),

        # Single symbol
        (
            {"A": 1.0},
            "AAAAAA",
        ),

        # Repeated symbol
        (
            {"A": 0.5, "B": 0.3, "C": 0.2},
            "BBBBBBBB",
        ),

        # Empty message
        (
            {"A": 0.6, "B": 0.4},
            "",
        ),

        # Larger alphabet
        (
            {
                "A": 0.3,
                "B": 0.25,
                "C": 0.2,
                "D": 0.15,
                "E": 0.1,
            },
            "ABCDEEDCBAABCDE",
        ),
    ],
)
def test_huffman_round_trip(probabilities, message):
    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    encoded = huffman_encode(message, codebook)
    decoded = huffman_decode(encoded, tree)

    assert decoded == message
    assert all(bit in "01" for bit in encoded)


import jax
import jax.numpy as jnp


def test_huffman_random_round_trip():
    probabilities = {
        "A": 0.5,
        "B": 0.25,
        "C": 0.125,
        "D": 0.125,
    }

    tree = build_huffman_tree(probabilities)
    codebook = generate_codebook(tree)

    key = jax.random.key(42)

    symbols = list(probabilities.keys())
    probs = jnp.array(list(probabilities.values()))

    for length in [1, 10, 100, 1000, 10_000]:
        key, subkey = jax.random.split(key)

        indices = jax.random.choice(
            subkey,
            len(symbols),
            shape=(length,),
            p=probs,
        )

        message = "".join(symbols[int(i)] for i in indices)

        encoded = huffman_encode(message, codebook)
        decoded = huffman_decode(encoded, tree)

        assert decoded == message

