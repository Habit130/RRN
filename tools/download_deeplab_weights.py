import argparse

from util.assets import ensure_deeplab_init_weights


def main():
    parser = argparse.ArgumentParser(description='Download the official DeepLab init checkpoint.')
    parser.add_argument(
        '--output',
        default='data/weights/deeplab_resnet_init.ckpt',
        help='Checkpoint prefix path to populate.',
    )
    args = parser.parse_args()
    ensure_deeplab_init_weights(args.output)


if __name__ == '__main__':
    main()
