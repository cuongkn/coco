from src.models.components.block.residual import ResidualBlockConv2d


Blocks = {
    "Residual": ResidualBlockConv2d
}


def init_block(name):
    """Initializes block of backbone"""
    avai_backbones = list(Blocks.keys())
    if name not in avai_backbones:
        raise ValueError('Invalid backbone name. Received "{}", '
                         'but expected to be one of {}'.format(
                             name, avai_backbones))
    return Blocks[name]

def get_all_blocks():
    return tuple(Blocks.values())