from __future__ import division

import argparse
import json
import math
import os
import sys

import numpy as np
import skimage

from LSTM_model_convlstm_p543 import LSTM_model
from util import data_reader
from util import im_processing, text_processing
from util.assets import ensure_deeplab_init_weights
from util.metrics import aggregate_binary_metrics, compute_binary_metrics, save_binary_mask, write_metrics_json
from util.processing_tools import compute_accuracy
from util.tf_compat import tf


DEFAULT_MU = np.array((104.00698793, 116.66876762, 122.67891434), dtype=np.float32)
INPUT_H = 320
INPUT_W = 320
NUM_STEPS = 20


def get_data_paths(dataset, setname):
    return './%s/%s_batch/' % (dataset, setname), '%s_%s' % (dataset, setname)


def get_vocab_file(dataset):
    if dataset == 'referit':
        return './data/vocabulary_referit.txt'
    if dataset == 'plantseg':
        return './data/vocabulary_plantseg.txt'
    return './data/vocabulary_Gref.txt'


def get_vocab_size(dataset):
    return len(text_processing.load_vocab_dict_from_file(get_vocab_file(dataset)))


def get_checkpoint_prefix(tfmodel_folder, dataset, epoch):
    return os.path.join(tfmodel_folder, '%s_epoch_%03d.tfmodel' % (dataset, epoch))


def get_state_path(tfmodel_folder, dataset):
    return os.path.join(tfmodel_folder, '%s_training_state.json' % dataset)


def scalar_value(value):
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(()).item()
    return value


def load_training_state(tfmodel_folder, dataset):
    state_path = get_state_path(tfmodel_folder, dataset)
    if not os.path.exists(state_path):
        return None
    with open(state_path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def save_training_state(tfmodel_folder, dataset, payload):
    write_metrics_json(get_state_path(tfmodel_folder, dataset), payload)


def resolve_checkpoint(tfmodel_folder, dataset, checkpoint_spec):
    if checkpoint_spec == 'best':
        state = load_training_state(tfmodel_folder, dataset)
        if not state or not state.get('best_checkpoint'):
            raise RuntimeError('No best checkpoint recorded under %s' % tfmodel_folder)
        return state['best_checkpoint']

    if checkpoint_spec.isdigit():
        epoch_value = int(checkpoint_spec)
        candidates = [
            get_checkpoint_prefix(tfmodel_folder, dataset, epoch_value),
            os.path.join(tfmodel_folder, '%s_iter_%d.tfmodel' % (dataset, epoch_value)),
        ]
        for candidate in candidates:
            if tf.train.checkpoint_exists(candidate) or os.path.exists(candidate):
                return candidate
        raise RuntimeError('Checkpoint %s not found in %s' % (checkpoint_spec, tfmodel_folder))

    if tf.train.checkpoint_exists(checkpoint_spec) or os.path.exists(checkpoint_spec):
        return checkpoint_spec
    raise RuntimeError('Checkpoint %s not found.' % checkpoint_spec)


def maybe_apply_densecrf(prob_map, proc_im):
    try:
        from pydensecrf import densecrf
    except ImportError as exc:
        raise RuntimeError('DenseCRF requested but pydensecrf is not installed.') from exc

    unary_fg = -np.log(np.clip(prob_map, 1e-8, 1.0))
    unary_bg = -np.log(np.clip(1.0 - prob_map, 1e-8, 1.0))
    unary = np.concatenate(
        [np.expand_dims(unary_bg, axis=0), np.expand_dims(unary_fg, axis=0)],
        axis=0,
    ).reshape((2, -1))

    height, width = prob_map.shape
    d = densecrf.DenseCRF2D(width, height, 2)
    d.setUnaryEnergy(unary)
    d.addPairwiseGaussian(sxy=3, compat=3)
    d.addPairwiseBilateral(sxy=20, srgb=3, rgbim=proc_im, compat=10)
    refined = np.argmax(d.inference(5), axis=0).reshape((height, width)).astype(np.uint8)
    return refined


def prepare_train_batch(batch, mu):
    text = batch['text_batch'].astype(np.int32)
    im = batch['im_batch'].astype(np.float32)
    mask = batch['mask_batch'].astype(np.float32)

    im = im[:, :, ::-1]
    im -= mu
    return text, im, np.expand_dims(mask, axis=2)


def evaluate_checkpoint(weights, dataset, setname, mu, results_dir=None, save_predictions=False, dcrf=False):
    graph = tf.Graph()
    with graph.as_default():
        model = LSTM_model(H=INPUT_H, W=INPUT_W, mode='eval', vocab_size=get_vocab_size(dataset))
        saver = tf.train.Saver()
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True

        data_folder, data_prefix = get_data_paths(dataset, setname)
        reader = data_reader.DataReader(data_folder, data_prefix, shuffle=False)
        metrics_records = []

        with tf.Session(config=config) as sess:
            sess.run(tf.global_variables_initializer())
            saver.restore(sess, weights)

            progress_step = max(1, reader.num_batch // 50)
            for n_iter in range(reader.num_batch):
                if n_iter % progress_step == 0:
                    sys.stdout.write('.')
                    sys.stdout.flush()

                batch = reader.read_batch(is_log=False)
                text = batch['text_batch'].astype(np.int32)
                im = batch['im_batch']
                mask = batch['mask_batch'].astype(np.float32)

                proc_im = skimage.img_as_ubyte(im_processing.resize_and_pad(im, INPUT_H, INPUT_W))
                proc_im_input = proc_im.astype(np.float32)
                proc_im_input = proc_im_input[:, :, ::-1]
                proc_im_input -= mu

                sigm_val = sess.run(
                    model.sigm,
                    feed_dict={
                        model.words: np.expand_dims(text, axis=0),
                        model.im: np.expand_dims(proc_im_input, axis=0),
                    },
                )

                prob_map = np.squeeze(sigm_val)
                pred_raw = (prob_map >= 0.5).astype(np.uint8)
                if dcrf:
                    pred_raw = maybe_apply_densecrf(prob_map, proc_im)

                predicts = im_processing.resize_and_crop(pred_raw, mask.shape[0], mask.shape[1]) >= 0.5
                metric_record = compute_binary_metrics(predicts, mask > 0)
                metrics_records.append(metric_record)

                if save_predictions and results_dir:
                    mask_rel_path = scalar_value(batch.get('mask_path', 'sample_%06d.png' % n_iter))
                    output_path = os.path.join(results_dir, mask_rel_path)
                    save_binary_mask(predicts.astype(np.uint8), output_path)

            sys.stdout.write('\n')

    aggregated = aggregate_binary_metrics(metrics_records)
    aggregated['checkpoint'] = weights
    aggregated['split'] = setname
    return aggregated


def train(args, mu):
    if args.download_weights:
        ensure_deeplab_init_weights(args.weights)

    data_folder, data_prefix = get_data_paths(args.d, args.t)
    reader = data_reader.DataReader(data_folder, data_prefix)
    steps_per_epoch = int(math.ceil(float(reader.num_batch) / float(args.bs)))

    if not os.path.isdir(args.f):
        os.makedirs(args.f)

    graph = tf.Graph()
    with graph.as_default():
        model = LSTM_model(
            mode='train',
            vocab_size=get_vocab_size(args.d),
            start_lr=args.lr,
            batch_size=args.bs,
            conv5=args.conv5,
        )

        load_var = {
            var.op.name: var for var in tf.global_variables()
            if var.name.startswith('res') or var.name.startswith('bn') or var.name.startswith('conv1')
        }
        snapshot_loader = tf.train.Saver(load_var)
        snapshot_saver = tf.train.Saver(max_to_keep=args.epochs + 2)
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True

        with tf.Session(config=config) as sess:
            sess.run(tf.global_variables_initializer())
            snapshot_loader.restore(sess, args.weights)

            cls_loss_avg = 0.0
            avg_accuracy_all, avg_accuracy_pos, avg_accuracy_neg = 0.0, 0.0, 0.0
            decay = 0.99
            history = []
            best_metric = -1.0
            best_epoch = None
            best_checkpoint = None

            for epoch in range(1, args.epochs + 1):
                for step in range(steps_per_epoch):
                    text_batch = np.zeros((args.bs, model.num_steps), dtype=np.int32)
                    image_batch = np.zeros((args.bs, model.H, model.W, 3), dtype=np.float32)
                    mask_batch = np.zeros((args.bs, model.H, model.W, 1), dtype=np.float32)

                    for n_batch in range(args.bs):
                        batch = reader.read_batch(is_log=(n_batch == 0 and step == 0))
                        text, image, mask = prepare_train_batch(batch, mu)
                        text_batch[n_batch, ...] = text
                        image_batch[n_batch, ...] = image
                        mask_batch[n_batch, ...] = mask

                    _, cls_loss_val, lr_val, scores_val, label_val = sess.run(
                        [model.train_step, model.cls_loss, model.learning_rate, model.pred, model.target],
                        feed_dict={
                            model.words: text_batch,
                            model.im: image_batch,
                            model.target_fine: mask_batch,
                        },
                    )

                    cls_loss_avg = decay * cls_loss_avg + (1 - decay) * cls_loss_val
                    accuracy_all, accuracy_pos, accuracy_neg = compute_accuracy(scores_val, label_val)
                    avg_accuracy_all = decay * avg_accuracy_all + (1 - decay) * accuracy_all
                    avg_accuracy_pos = decay * avg_accuracy_pos + (1 - decay) * accuracy_pos
                    avg_accuracy_neg = decay * avg_accuracy_neg + (1 - decay) * accuracy_neg

                checkpoint_prefix = get_checkpoint_prefix(args.f, args.d, epoch)
                snapshot_saver.save(sess, checkpoint_prefix)
                print(
                    'epoch = %d, loss(avg) = %f, lr = %f, acc(avg) = %f/%f/%f'
                    % (epoch, cls_loss_avg, lr_val, avg_accuracy_all, avg_accuracy_pos, avg_accuracy_neg)
                )

                val_metrics = evaluate_checkpoint(
                    weights=checkpoint_prefix,
                    dataset=args.d,
                    setname=args.val_split,
                    mu=mu,
                    results_dir=None,
                    save_predictions=False,
                    dcrf=False,
                )
                val_metrics['epoch'] = epoch
                history.append(val_metrics)
                write_metrics_json(
                    os.path.join(args.f, '%s_val_epoch_%03d.json' % (args.d, epoch)),
                    val_metrics,
                )

                if val_metrics['IoU'] > best_metric:
                    best_metric = val_metrics['IoU']
                    best_epoch = epoch
                    best_checkpoint = checkpoint_prefix

                save_training_state(
                    args.f,
                    args.d,
                    {
                        'dataset': args.d,
                        'epochs': args.epochs,
                        'best_epoch': best_epoch,
                        'best_checkpoint': best_checkpoint,
                        'selection_metric': 'IoU',
                        'history': history,
                    },
                )

    print('Training finished. Best epoch: %s' % best_epoch)


def test(args, mu):
    checkpoint = resolve_checkpoint(args.f, args.d, args.checkpoint)
    metrics = evaluate_checkpoint(
        weights=checkpoint,
        dataset=args.d,
        setname=args.t,
        mu=mu,
        results_dir=args.results_dir,
        save_predictions=args.save_predictions,
        dcrf=args.c,
    )
    write_metrics_json(os.path.join(args.results_dir, '%s_%s_metrics.json' % (args.d, args.t)), metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-g', type=str, default='0')
    parser.add_argument('-i', type=int, default=0)
    parser.add_argument('-s', type=int, default=0)
    parser.add_argument('-m', type=str, required=True)
    parser.add_argument('-d', type=str, default='plantseg')
    parser.add_argument('-t', type=str, default='train')
    parser.add_argument('-f', type=str, required=True)
    parser.add_argument('-lr', type=float, default=0.00025)
    parser.add_argument('-bs', type=int, default=1)
    parser.add_argument('-v', default=False, action='store_true')
    parser.add_argument('-c', default=False, action='store_true')
    parser.add_argument('-conv5', default=False, action='store_true')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--checkpoint', type=str, default='best')
    parser.add_argument('--weights', type=str, default='./data/weights/deeplab_resnet_init.ckpt')
    parser.add_argument('--download-weights', dest='download_weights', action='store_true')
    parser.add_argument('--no-download-weights', dest='download_weights', action='store_false')
    parser.set_defaults(download_weights=True)
    parser.add_argument('--val-split', type=str, default='val')
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--save-predictions', dest='save_predictions', action='store_true')
    parser.add_argument('--no-save-predictions', dest='save_predictions', action='store_false')
    parser.set_defaults(save_predictions=True)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.g

    if args.m == 'train' and args.i > 0:
        args.epochs = args.i
    elif args.m == 'test' and args.i > 0 and args.checkpoint == 'best':
        args.checkpoint = str(args.i)

    if args.v:
        import matplotlib.pyplot as plt  # noqa: F401

    if args.m == 'train':
        train(args, DEFAULT_MU)
    elif args.m == 'test':
        test(args, DEFAULT_MU)
    else:
        raise ValueError('Unknown mode %s' % args.m)
