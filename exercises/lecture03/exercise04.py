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
        2000, 5000, 10_000, 50_000, 100_000
    ]

    true_entropy = entropy(jnp.array([1 - p, p]))

    compression_rates = {}
    probability_masses = {}
    effective_rates = {}

    for epsilon in epsilons:
        rates = []
        masses = []
        effective = []

        for l in sequence_lengths:
            log_fraction_typical, prob_mass_typical = (
                typical_set_statistics(l, p, epsilon)
            )

            log_fraction_typical = (
                log_fraction_typical / jnp.log(2.0)
            )

            log_num_typical = l + log_fraction_typical

            # An empty typical set has no compression rate.
            if not bool(jnp.isfinite(log_fraction_typical)):
                compression_rate = float("nan")
                expected_length = l + 1
            else:
                compression_rate = log_num_typical / l

                # Bits required to index a typical sequence.
                typical_bits = jnp.maximum(
                    0, jnp.ceil(log_num_typical)
                )

                expected_length = (
                    prob_mass_typical * (1 + typical_bits)
                    + (1 - prob_mass_typical) * (1 + l)
                )

            compression_ratio = expected_length / l

            rates.append(float(compression_rate))
            masses.append(float(prob_mass_typical))
            effective.append(float(compression_ratio))

        compression_rates[epsilon] = rates
        probability_masses[epsilon] = masses
        effective_rates[epsilon] = effective


    # Compression rate of the typical set
    plt.figure()

    for epsilon in epsilons:
        plt.plot(
            sequence_lengths,
            compression_rates[epsilon],
            "o-",
            label=f"ε = {epsilon}",
        )

    plt.axhline(
        float(true_entropy),
        linestyle="--",
        label="True entropy",
    )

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


    # Lossless compression ratio
    plt.figure()

    for epsilon in epsilons:
        plt.plot(
            sequence_lengths,
            effective_rates[epsilon],
            "o-",
            label=f"ε = {epsilon}",
        )

    plt.axhline(
        true_entropy,
        linestyle="--",
        label="Shannon limit",
    )

    plt.axhline(
        1,
        color="gray",
        linestyle=":",
        label="No compression",
    )

    plt.xscale("log")
    plt.xlabel("Sequence length")
    plt.ylabel("Effective Compression Rate")
    plt.title("Effective Lossless Compression Rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


    plt.show()




if __name__ == "__main__":
    main()