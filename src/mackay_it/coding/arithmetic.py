import jax.numpy as jnp


def arithmetic_encode_interval(
    message: str,
    probabilities: dict[str, float],
) -> tuple[float, float]:
    """
    Compute the final arithmetic coding interval
    for a message.

    Parameters
    ----------
    message : str
        Sequence of source symbols.
    probabilities : dict[str, float]
        Probability distribution over symbols.

    Returns
    -------
    tuple[float, float]
        Lower and upper bounds of the final interval.
    """
    def compute_interval(symbol, probabilities):
        left = 0
        for c, p in probabilities.items():
            if c is symbol:
                break
            left += p

        right = left + probabilities[symbol]
        return (left, right)


    def update_interval(prev_interval, curr_interval):
        left = prev_interval[0] + curr_interval[0]*(prev_interval[1] - prev_interval[0])
        right = prev_interval[0] + curr_interval[1]*(prev_interval[1] - prev_interval[0]) 
        return (left, right)

    interval = (0, 1.0)
    for symbol in list(message):
        if interval is None:
            interval = compute_interval(symbol, probabilities)
        else:
            interval = update_interval(interval, compute_interval(symbol, probabilities))

    return interval



def arithmetic_decode(
    value: float,
    message_length: int,
    probabilities: dict[str, float],
) -> str:
    """
    Decode a number using arithmetic coding.

    Parameters
    ----------
    value : float
        A number inside the final encoding interval.
    message_length : int
        Number of symbols to decode.
    probabilities : dict[str, float]
        Source probability distribution.

    Returns
    -------
    str
        Decoded message.
    """
    if value < 0.0 or value >= 1.0:
        raise ValueError
    if message_length < 0:
        raise ValueError

    def compute_interval(symbol, probabilities):
        left = 0
        for c, p in probabilities.items():
            if c is symbol:
                break
            left += p

        right = left + probabilities[symbol]
        return (left, right)

    def update_value(value, prev_symbol):
        prev_interval = compute_interval(prev_symbol, probabilities)
        value = (value - prev_interval[0]) / (prev_interval[1] - prev_interval[0])
        return value

    def compute_first_symbol(value, probabilities):
        for symbol in probabilities.keys():
            interval = compute_interval(symbol, probabilities)
            if value >= interval[0] and value < interval[1]:
                return symbol

        return ""

    result = ""
    for _ in range(message_length):
        symbol = compute_first_symbol(value, probabilities)
        value = update_value(value, symbol)
        result += symbol

    return result


    



if __name__ == "__main__":

    probabilities = {
    "A": 0.5,
    "B": 0.3,
    "C": 0.2,
    }

    message = "ABA"
    interval = arithmetic_encode_interval(message, probabilities)
    print(interval)
    encoded = (interval[0] + interval[1])/2
    message = arithmetic_decode(encoded, message_length=3, probabilities=probabilities)
    print(message)