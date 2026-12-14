import jax
import heapq


def build_huffman_tree(
    probabilities: dict[str, float],
):
    """
    Construct a Huffman coding tree from
    symbol probabilities.

    Parameters
    ----------
    probabilities : dict[str, float]
        Mapping from symbols to probabilities.

    Returns
    -------
    Root node of the Huffman tree.

    """
    if len(probabilities) == 0:
        raise ValueError()

    heap = [(prob, id, symbol) for id, (symbol, prob) in enumerate(probabilities.items())]
    heapq.heapify(heap)
    max_idx = len(heap)
    while len(heap) > 1:
        prob1, _, node1 = heapq.heappop(heap)
        prob2, _, node2 = heapq.heappop(heap)
        max_idx += 1
        new_node = (prob1 + prob2, max_idx, {"left": node1, "right": node2})
        heapq.heappush(heap, new_node)


    return heap[0][2]


def generate_codebook(tree) -> dict[str, str]:
    """
    Generate binary codewords from a Huffman tree.

    Parameters
    ----------
    tree
        Huffman tree produced by build_huffman_tree().

    Returns
    -------
    dict[str, str]
        Mapping from symbols to binary codewords.
    """
    if isinstance(tree, str):
        return {tree: "0"}
    result = {}
    def expand_node(prefix, node):
        left = node["left"]
        if type(left) == str:
            result[left] = prefix + "0"
        else:
            expand_node(prefix + "0", left)
        right = node["right"]
        if type(right) == str:
            result[right] = prefix + "1"
        else:
            expand_node(prefix + "1", right)

    expand_node("", tree)
    return result



def huffman_encode(
    message: str,
    codebook: dict[str, str],
) -> str:
    """
    Encode a message using a Huffman codebook.

    Parameters
    ----------
    message : str
        Sequence of source symbols.
    codebook : dict[str, str]
        Maps symbols to binary codewords.

    Returns
    -------
    str
        Concatenated binary representation.
    """
    f = lambda c: codebook[c]
    codes = [f(c) for c in message]
    return "".join(codes)



def huffman_decode(
    encoded: str,
    tree,
) -> str:
    """
    Decode a Huffman-encoded binary string.

    Parameters
    ----------
    encoded : str
        Encoded binary message.
    tree
        Huffman tree used during encoding.

    Returns
    -------
    str
        Original message.
    """
    codebook = generate_codebook(tree)
    rev_codebook = {val:key for key, val in codebook.items()}
    decoded_str = ""

    i = 0
    while i < len(encoded):
        j = i
        while j < len(encoded):
            if encoded[i:j+1] in rev_codebook:
                decoded_str += rev_codebook[encoded[i:j+1]]
                break
            else:
                j += 1
        i = j + 1
    return decoded_str



codebook = {
    "A": "0",
    "B": "10",
    "C": "110",
    "D": "111",
}


