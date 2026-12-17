import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from mackay_it.information.entropy import entropy
from mackay_it.coding.huffman import (
    build_huffman_tree,
    generate_codebook,
    huffman_encode,
    huffman_decode,
)


def main():
    key = jax.random.key(42)

    num_symbols = 100_000

    distributions = {
        "Uniform": {
            "A": 0.25, "B": 0.25,
            "C": 0.25, "D": 0.25,
        },
        "Dyadic": {
            "A": 0.5, "B": 0.25,
            "C": 0.125, "D": 0.125,
        },
        "Moderately biased": {
            "A": 0.4, "B": 0.3,
            "C": 0.2, "D": 0.1,
        },
        "Highly biased": {
            "A": 0.9, "B": 0.05,
            "C": 0.03, "D": 0.02,
        },
    }

    entropies = []
    expected_lengths = []
    empirical_lengths = []

    for name, probabilities in distributions.items():
        symbols = list(probabilities.keys())
        probs = jnp.array(list(probabilities.values()))

        # Build Huffman code
        tree = build_huffman_tree(probabilities)
        codebook = generate_codebook(tree)

        # Theoretical entropy
        H = entropy(probs)

        # Expected Huffman codeword length
        expected_length = sum(
            probabilities[symbol] * len(codebook[symbol])
            for symbol in symbols
        )

        # Generate random message
        key, subkey = jax.random.split(key)

        indices = jax.random.choice(
            subkey,
            len(symbols),
            shape=(num_symbols,),
            p=probs,
        )

        message = "".join(
            symbols[int(i)] for i in indices
        )

        # Encode and decode
        encoded = huffman_encode(message, codebook)
        decoded = huffman_decode(encoded, tree)

        assert decoded == message

        # Empirical bits per symbol
        empirical_length = len(encoded) / num_symbols

        entropies.append(float(H))
        expected_lengths.append(float(expected_length))
        empirical_lengths.append(empirical_length)

        print(f"\n{name}")
        print(f"  Entropy:          {float(H):.6f}")
        print(f"  Expected length:  {expected_length:.6f}")
        print(f"  Empirical length: {empirical_length:.6f}")
        print(f"  Codebook:         {codebook}")

    # Plot comparison
    labels = list(distributions.keys())
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width,
        entropies,
        width,
        label="Shannon entropy",
    )

    ax.bar(
        x,
        expected_lengths,
        width,
        label="Expected Huffman length",
    )

    ax.bar(
        x + width,
        empirical_lengths,
        width,
        label="Empirical Huffman length",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Bits per source symbol")
    ax.set_title("Huffman Coding Efficiency")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()