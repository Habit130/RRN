import sys
import os
import argparse
import numpy as np
import json
import skimage
import skimage.io
from collections import Counter

from util import im_processing, text_processing
from util.io import load_referit_gt_mask as load_gt_mask


def build_referit_batches(setname, T, input_H, input_W):
    # data directory
    im_dir = './data/referit/images/'
    mask_dir = './data/referit/mask/'
    query_file = './data/referit_query_' + setname + '.json'
    vocab_file = './data/vocabulary_referit.txt'

    # saving directory
    data_folder = './referit/' + setname + '_batch/'
    data_prefix = 'referit_' + setname
    if not os.path.isdir(data_folder):
        os.makedirs(data_folder)

    # load annotations
    query_dict = json.load(open(query_file))
    im_list = query_dict.keys()
    vocab_dict = text_processing.load_vocab_dict_from_file(vocab_file)

    # collect training samples
    samples = []
    for n_im, name in enumerate(im_list):
        im_name = name.split('_', 1)[0] + '.jpg'
        mask_name = name + '.mat'
        for sent in query_dict[name]:
            samples.append((im_name, mask_name, sent))

    # save batches to disk
    num_batch = len(samples)
    for n_batch in range(num_batch):
        print('saving batch %d / %d' % (n_batch + 1, num_batch))
        im_name, mask_name, sent = samples[n_batch]
        im = skimage.io.imread(im_dir + im_name)
        mask = load_gt_mask(mask_dir + mask_name).astype(np.float32)

        if 'train' in setname:
            im = skimage.img_as_ubyte(im_processing.resize_and_pad(im, input_H, input_W))
            mask = im_processing.resize_and_pad(mask, input_H, input_W)
        if im.ndim == 2:
            im = np.tile(im[:, :, np.newaxis], (1, 1, 3))

        text = text_processing.preprocess_sentence(sent, vocab_dict, T)

        np.savez(file = data_folder + data_prefix + '_' + str(n_batch) + '.npz',
            text_batch = text,
            im_batch = im,
            mask_batch = (mask > 0),
            sent_batch = [sent])


def build_coco_batches(dataset, setname, T, input_H, input_W):
    sys.path.append('./external/coco/PythonAPI')
    from refer import REFER
    from pycocotools import mask as cocomask

    im_dir = './data/coco/images'
    im_type = 'train2014'
    vocab_file = './data/vocabulary_Gref.txt'

    data_folder = './' + dataset + '/' + setname + '_batch/'
    data_prefix = dataset + '_' + setname
    if not os.path.isdir(data_folder):
        os.makedirs(data_folder)

    if dataset == 'Gref':
        refer = REFER('./external/refer/data', dataset = 'refcocog', splitBy = 'google')
    elif dataset == 'unc':
        refer = REFER('./external/refer/data', dataset = 'refcoco', splitBy = 'unc')
    elif dataset == 'unc+':
        refer = REFER('./external/refer/data', dataset = 'refcoco+', splitBy = 'unc')
    else:
        raise ValueError('Unknown dataset %s' % dataset)
    refs = [refer.Refs[ref_id] for ref_id in refer.Refs if refer.Refs[ref_id]['split'] == setname]
    vocab_dict = text_processing.load_vocab_dict_from_file(vocab_file)

    n_batch = 0
    for ref in refs:
        im_name = 'COCO_' + im_type + '_' + str(ref['image_id']).zfill(12)
        im = skimage.io.imread('%s/%s/%s.jpg' % (im_dir, im_type, im_name))
        seg = refer.Anns[ref['ann_id']]['segmentation']
        rle = cocomask.frPyObjects(seg, im.shape[0], im.shape[1])
        mask = np.max(cocomask.decode(rle), axis = 2).astype(np.float32)

        if 'train' in setname:
            im = skimage.img_as_ubyte(im_processing.resize_and_pad(im, input_H, input_W))
            mask = im_processing.resize_and_pad(mask, input_H, input_W)
        if im.ndim == 2:
            im = np.tile(im[:, :, np.newaxis], (1, 1, 3))

        for sentence in ref['sentences']:
            print('saving batch %d' % (n_batch + 1))
            sent = sentence['sent']
            text = text_processing.preprocess_sentence(sent, vocab_dict, T)

            np.savez(file = data_folder + data_prefix + '_' + str(n_batch) + '.npz',
                text_batch = text,
                im_batch = im,
                mask_batch = (mask > 0),
                sent_batch = [sent])
            n_batch += 1


def collect_plantseg_words(records, caption_index):
    words = Counter()
    splitter = text_processing.SENTENCE_SPLIT_REGEX
    for record in records:
        sentence = record['caption'][caption_index].strip()
        tokens = [token.lower() for token in splitter.split(sentence) if len(token.strip()) > 0]
        if tokens and tokens[-1] == '.':
            tokens = tokens[:-1]
        words.update(tokens)
    return words


def write_vocab_file(vocab_path, words):
    vocab = ['<pad>', '<unk>'] + sorted(word for word in words if word not in ('<pad>', '<unk>'))
    parent = os.path.dirname(vocab_path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(vocab_path, 'w', encoding='utf-8') as handle:
        for word in vocab:
            handle.write(word + '\n')


def build_plantseg_batches(setname, T, input_H, input_W, caption_index, dataset_root):
    metadata_path = os.path.join(dataset_root, 'main.json')
    with open(metadata_path, 'r', encoding='utf-8') as handle:
        records = json.load(handle)

    split_records = [record for record in records if record['split'] == setname]
    vocab_file = './data/vocabulary_plantseg.txt'
    if not os.path.exists(vocab_file):
        write_vocab_file(vocab_file, collect_plantseg_words(records, caption_index))
    vocab_dict = text_processing.load_vocab_dict_from_file(vocab_file)

    data_folder = './plantseg/' + setname + '_batch/'
    data_prefix = 'plantseg_' + setname
    if not os.path.isdir(data_folder):
        os.makedirs(data_folder)

    for n_batch, record in enumerate(split_records):
        print('saving batch %d / %d' % (n_batch + 1, len(split_records)))
        im_path = os.path.join(dataset_root, record['image'])
        mask_path = os.path.join(dataset_root, record['mask'])

        im = skimage.io.imread(im_path)
        mask = skimage.io.imread(mask_path).astype(np.float32) > 0
        if im.ndim == 2:
            im = np.tile(im[:, :, np.newaxis], (1, 1, 3))

        im_h, im_w = im.shape[:2]
        sentence = record['caption'][caption_index]
        text = text_processing.preprocess_sentence(sentence, vocab_dict, T)

        proc_im = im
        proc_mask = mask.astype(np.float32)
        if setname == 'train':
            proc_im = skimage.img_as_ubyte(im_processing.resize_and_pad(im, input_H, input_W))
            proc_mask = im_processing.resize_and_pad(proc_mask, input_H, input_W)

        np.savez(
            file=data_folder + data_prefix + '_' + str(n_batch) + '.npz',
            text_batch=np.asarray(text, dtype=np.int32),
            im_batch=proc_im,
            mask_batch=(proc_mask > 0),
            sent_batch=np.asarray([sentence]),
            sample_id=np.asarray(record['id']),
            mask_path=np.asarray(record['mask']),
            image_path=np.asarray(record['image']),
            orig_h=np.asarray(im_h, dtype=np.int32),
            orig_w=np.asarray(im_w, dtype=np.int32),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', type = str, default = 'referit') # 'unc', 'unc+', 'Gref', 'plantseg'
    parser.add_argument('-t', type = str, default = 'trainval') # 'test', val', 'testA', 'testB'
    parser.add_argument('--caption-index', type=int, default=3)
    parser.add_argument('--plantseg-root', type=str, default='../plantseg')

    args = parser.parse_args()
    T = 20
    input_H = 320
    input_W = 320
    if args.d == 'referit':
        build_referit_batches(setname = args.t, 
            T = T, input_H = input_H, input_W = input_W)
    elif args.d == 'plantseg':
        build_plantseg_batches(
            setname=args.t,
            T=T,
            input_H=input_H,
            input_W=input_W,
            caption_index=args.caption_index,
            dataset_root=args.plantseg_root,
        )
    else:
        build_coco_batches(dataset = args.d, setname = args.t,
            T = T, input_H = input_H, input_W = input_W)
