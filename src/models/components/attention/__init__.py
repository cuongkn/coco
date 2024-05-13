from .multi_head_self_attention import MultiHeadSelfAttention
from .single_head_self_attention import SingleHeadSelfAttention


Attentions = {
    "SingleHeadSelfAttention": SingleHeadSelfAttention,
    "MultiHeadSelfAttention": MultiHeadSelfAttention
}


def init_attention(name):
    """Initializes attention"""
    avai_attentions = list(Attentions.keys())
    if name not in avai_attentions:
        raise ValueError('Invalid attention name. Received "{}", '
                         'but expected to be one of {}'.format(
                             name, avai_attentions))
    return Attentions[name]


def get_all_attentions():
    return tuple(Attentions.values())