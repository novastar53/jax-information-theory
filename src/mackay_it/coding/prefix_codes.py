import jax
import jax.numpy as jnp



def is_prefix_free(
    codebook: dict[str, str],
) -> bool:
    """
    Determine whether a binary code is prefix-free.

    Parameters
    ----------
    codebook : dict[str, str]
        Maps each source symbol to its binary codeword.

    Returns
    -------
    bool
        True if no codeword is a prefix of another.
    """
    trie = {}
    for key in codebook:
        code = codebook[key]
        symbols = list(code)
        in_trie:bool = False
        curr = trie
        for s in symbols:
            if 'end' in curr:
                return False
            if s in curr:
                in_trie = True
            else:
                curr[s] = {}
                in_trie = False
            curr = curr[s]
        curr['end'] = True
        if in_trie:
            return False
    return True
            
