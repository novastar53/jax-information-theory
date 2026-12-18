import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from mackay_it.coding.arithmetic import arithmetic_encode_interval


def shortest_binary_code(lower, upper, max_bits=64):
    """
    Find a binary prefix whose entire dyadic interval
    lies inside [lower, upper).

    Intended for short messages using float arithmetic.
    """
    for n in range(1, max_bits + 1):
        scale = 1 << n

        k = math.ceil(lower * scale)

        if (k + 1) / scale <= upper:
            return format(k, f"0{n}b")

    raise ValueError("No code found within the precision limit")


def main():
    probabilities = {
        "A": 0.5,
        "B": 0.3,
        "C": 0.2,
    }

    message = "ABA"
    symbols = sorted(probabilities)

    intervals = [
        arithmetic_encode_interval(
            message[:i], probabilities
        )
        for i in range(len(message) + 1)
    ]

    lower, upper = intervals[-1]
    binary_code = shortest_binary_code(lower, upper)

    print(f"Message: {message}")
    print(f"Final interval: [{lower:.6f}, {upper:.6f})")
    print(f"Binary code: {binary_code}")
    print(f"Code length: {len(binary_code)} bits")

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(11, 7),
        height_ratios=[1, 1.5],
    )

    fig.suptitle(
        "Arithmetic Coding: Progressive Interval Refinement",
        fontsize=15,
    )

    def update(frame):
        ax1.clear()
        ax2.clear()

        current_lower, current_upper = intervals[frame]
        width = current_upper - current_lower

        # Top: subdivide the current interval
        cumulative = 0.0

        for symbol in symbols:
            prob = probabilities[symbol]

            start = current_lower + width * cumulative
            end = start + width * prob

            ax1.barh(
                0,
                end - start,
                left=start,
                height=0.4,
                alpha=0.65,
                edgecolor="black",
            )

            ax1.text(
                (start + end) / 2,
                0,
                symbol,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
            )

            cumulative += prob

        padding = width * 0.05

        ax1.set_xlim(
            current_lower - padding,
            current_upper + padding,
        )

        ax1.set_ylim(-0.5, 0.5)
        ax1.set_yticks([])
        ax1.set_title("Current Interval Subdivision")

        # Bottom: show interval history
        for i in range(frame + 1):
            l, u = intervals[i]

            ax2.barh(
                i,
                u - l,
                left=l,
                height=0.5,
            )

            ax2.text(
                u + 0.015,
                i,
                f"[{l:.4f}, {u:.4f})",
                va="center",
                fontsize=10,
            )

        ax2.set_xlim(0, 1.12)
        ax2.set_ylim(-0.7, len(intervals) - 0.3)
        ax2.set_yticks(range(len(intervals)))

        labels = ["Initial"] + [
            message[:i]
            for i in range(1, len(message) + 1)
        ]

        ax2.set_yticklabels(labels)
        ax2.invert_yaxis()

        ax2.set_xlabel("Interval position")
        ax2.set_title("Interval Refinement History")

        if frame < len(message):
            fig.suptitle(
                f"Arithmetic Coding — Next symbol: {message[frame]}",
                fontsize=15,
            )
        else:
            fig.suptitle(
                f"Final Binary Code: {binary_code}",
                fontsize=15,
            )

        plt.tight_layout()

    animation = FuncAnimation(
        fig,
        update,
        frames=len(intervals),
        interval=1000,
        repeat=False,
    )

    plt.show()

    return animation


if __name__ == "__main__":
    main()