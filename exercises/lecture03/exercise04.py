import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from mackay_it.information.entropy import entropy
from mackay_it.information.typicality import typical_set_statistics

jax.config.update("jax_enable_x64", True)


def main():
    p = 0.8
    epsilons = [0.2, 0.1, 0.05, 0.01, 0.001, 0.0001]

    sequence_lengths = [
        5, 10, 20, 50,
        100, 200, 500, 1000,
        2000, 5000, 10_000, 50_000
    ]

    true_entropy = entropy(jnp.array([1 - p, p]))

    compression_rates = {}
    probability_masses = {}

    for epsilon in epsilons:
        rates = []
        masses = []

        for l in sequence_lengths:
            log_fraction_typical, prob_mass_typical = (
                typical_set_statistics(l, p, epsilon)
            )

            log_fraction_typical = log_fraction_typical * jnp.log2(jnp.e)
            compression_rate = 1 + log_fraction_typical / l

            rates.append(compression_rate)
            masses.append(prob_mass_typical)

        compression_rates[epsilon] = rates
        probability_masses[epsilon] = masses

    # Compression rate
    plt.figure()

    for epsilon in epsilons:
        plt.plot(
            sequence_lengths,
            compression_rates[epsilon],
            "o-",
            label=f"ε = {epsilon}",
        )

    plt.axhline(true_entropy, linestyle="--", label="True entropy")
    plt.xscale("log")
    plt.xlabel("Sequence length")
    plt.ylabel("Compression rate (bits per symbol)")
    plt.title("Compression Rate of the Typical Set")
    plt.legend()
    plt.tight_layout()

    # Probability mass
    plt.figure()

    for epsilon in epsilons:
        plt.plot(
            sequence_lengths,
            probability_masses[epsilon],
            "o-",
            label=f"ε = {epsilon}",
        )

    plt.axhline(1, linestyle="--")
    plt.xscale("log")
    plt.xlabel("Sequence length")
    plt.ylabel("Probability mass")
    plt.title("Probability Mass of the Typical Set")
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()