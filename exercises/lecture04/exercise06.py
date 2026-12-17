import jax.numpy as jnp
import matplotlib.pyplot as plt

from itertools import product

from mackay_it.information.entropy import entropy
from mackay_it.coding.huffman import (
    build_huffman_tree,
    generate_codebook,
)


def main():
    probabilities = {
        "A": 0.9,
        "B": 0.05,
        "C": 0.03,
        "D": 0.02,
    }

    block_lengths = [1, 2, 3, 4, 5]

    symbols = list(probabilities.keys())
    probs = jnp.array(list(probabilities.values()))

    true_entropy = float(entropy(probs))

    compression_rates = []

    for n in block_lengths:
        # Generate all possible blocks of length n
        blocks = product(symbols, repeat=n)

        # Calculate probability of each block
        block_probabilities = {
            "".join(block): float(
                jnp.prod(jnp.array([probabilities[s] for s in block]))
            )
            for block in blocks
        }

        # Construct Huffman code for blocks
        tree = build_huffman_tree(block_probabilities)
        codebook = generate_codebook(tree)

        # Expected codeword length per block
        expected_length = sum(
            block_probabilities[block] * len(codebook[block])
            for block in block_probabilities
        )

        # Convert to bits per original source symbol
        compression_rate = expected_length / n
        compression_rates.append(compression_rate)

        print(
            f"Block length: {n}, "
            f"Number of blocks: {len(block_probabilities)}, "
            f"Rate: {compression_rate:.6f} bits/symbol"
        )

    # Plot
    plt.plot(
        block_lengths,
        compression_rates,
        "o-",
        label="Block Huffman coding",
    )

    plt.axhline(
        true_entropy,
        linestyle="--",
        label=f"Shannon entropy ({true_entropy:.4f})",
    )

    plt.xlabel("Block length")
    plt.ylabel("Bits per source symbol")
    plt.title("Block Huffman Coding Efficiency")
    plt.xticks(block_lengths)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()