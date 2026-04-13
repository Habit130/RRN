import os

DEEPLAB_INIT_URL = 'https://drive.google.com/uc?id=0B_rootXHuswsZ0E4Mjh1ZU5xZVU'


def ensure_deeplab_init_weights(target_prefix):
    """Download the official DeepLab init checkpoint when it is missing."""
    if os.path.exists(target_prefix):
        return target_prefix

    parent = os.path.dirname(target_prefix)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            'Missing gdown dependency required for automatic DeepLab weight download.'
        ) from exc

    print('Downloading official DeepLab init weights to %s' % target_prefix)
    result = gdown.download(
        url=DEEPLAB_INIT_URL,
        output=target_prefix,
        quiet=False,
        fuzzy=True,
    )
    if not result or not os.path.exists(target_prefix):
        raise RuntimeError('Failed to download %s' % target_prefix)
    return target_prefix
