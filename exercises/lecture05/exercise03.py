import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from mackay_it.coding.arithmetic import (
    arithmetic_encode_interval,
    arithmetic_decode,
)


def main():
    key = jax.random.key(42)

    probabilities = {
        "A": 0.5,
        "B": 0.3,
        "C": 0.2,
    }

    symbols = list(probabilities.keys())
    probs = jnp.array(list(probabilities.values()))

    message_lengths = [
        5, 10, 20, 30, 40, 50,
        60, 80, 100, 200, 500, 1000,
    ]

    observed_log_widths = []
    theoretical_log_widths = []
    round_trip_success = []

    for n in message_lengths:
        key, subkey = jax.random.split(key)

        indices = jax.random.choice(
            subkey,
            len(symbols),
            shape=(n,),
            p=probs,
        )

        message = "".join(
            symbols[int(i)] for i in indices
        )

        # TODO 1:
        # Encode the message and obtain the interval [lower, upper).
        lower, upper = arithmetic_encode_interval(message, probabilities)
        width = upper - lower

        # TODO 2:
        # Calculate the observed interval width.
        # Convert it to log2, handling width == 0.
        log2_width = float(jnp.log2(width))

        # TODO 3:
        # Calculate the theoretical log2 interval width
        # directly from the symbol probabilities.
        log2_width_calc = sum(float(jnp.log2(probabilities[c])) for c in message )

        # TODO 4:
        # Attempt to decode the midpoint of the interval.
        # Record whether decoding matches the original message.
        interval_midpoint = (width)/2
        decoded_message = arithmetic_decode(interval_midpoint, n, probabilities)
        decode_success = False
        if width > 0:
            midpoint = lower + width / 2

            try:
                decoded_message = arithmetic_decode(midpoint, n, probabilities)
                decode_success = decoded_message == message
            except(ValueError, ZeroDivisionError):
                decode_success = False
        

        # TODO 5:
        # Append the results to the three lists.
        observed_log_widths.append(log2_width)
        theoretical_log_widths.append(log2_width_calc)
        round_trip_success.append(decode_success)


    # Plot 1: Observed vs theoretical interval width
    plt.figure(figsize=(10, 6))

    plt.plot(
        message_lengths,
        observed_log_widths,
        "o-",
        label="Observed log₂(width)",
    )

    plt.plot(
        message_lengths,
        theoretical_log_widths,
        "s--",
        label="Theoretical log₂(width)",
    )

    plt.xlabel("Message length")
    plt.ylabel("log₂(Interval width)")
    plt.title("Arithmetic Coding: Floating-Point Precision")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Plot 2: Round-trip correctness
    plt.figure(figsize=(10, 4))

    plt.plot(
        message_lengths,
        round_trip_success,
        "o-",
    )

    plt.xlabel("Message length")
    plt.ylabel("Round-trip success")
    plt.title("Arithmetic Coding: Decoding Reliability")
    plt.yticks([0, 1], ["Failure", "Success"])
    plt.ylim(-0.1, 1.1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()