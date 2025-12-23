import re
import argparse
import hashlib
import time
from string import punctuation
import os
import json

import torch
import yaml
import numpy as np
from torch.utils.data import DataLoader
from g2p_en import G2p
from pypinyin import pinyin, Style

from utils.model import get_model, get_vocoder
from utils.tools import to_device, synth_samples
from dataset import TextDataset
from text import text_to_sequence

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_lexicon(lex_path):
    lexicon = {}
    with open(lex_path) as f:
        for line in f:
            temp = re.split(r"\s+", line.strip("\n"))
            word = temp[0]
            phones = temp[1:]
            if word.lower() not in lexicon:
                lexicon[word.lower()] = phones
    return lexicon


def preprocess_english(text, preprocess_config):
    text = text.rstrip(punctuation)
    lexicon = read_lexicon(preprocess_config["path"]["lexicon_path"])

    g2p = G2p()
    tokens = []
    word_end_token_indices = []
    words = re.split(r"([,;.\-\?\!\s+])", text)
    for w in words:
        w = (w or "").strip()
        if not w:
            continue

        if w.lower() in lexicon:
            phs = lexicon[w.lower()]
        else:
            phs = list(filter(lambda p: p != " ", g2p(w)))

        if not phs:
            continue

        tokens += phs
        word_end_token_indices.append(len(tokens) - 1)

    phones = "{" + " ".join(tokens) + "}"

    print("Raw Text Sequence: {}".format(text))
    print("Phoneme Sequence: {}".format(phones))
    sequence = np.array(
        text_to_sequence(
            phones, preprocess_config["preprocessing"]["text"]["text_cleaners"]
        )
    )

    return np.array(sequence), phones, tokens, word_end_token_indices


def preprocess_mandarin(text, preprocess_config):
    lexicon = read_lexicon(preprocess_config["path"]["lexicon_path"])

    tokens = []
    word_end_token_indices = []
    pinyins = [
        p[0]
        for p in pinyin(
            text, style=Style.TONE3, strict=False, neutral_tone_with_five=True
        )
    ]
    for p in pinyins:
        if p in lexicon:
            phs = lexicon[p]
        else:
            phs = ["sp"]

        tokens += phs
        word_end_token_indices.append(len(tokens) - 1)

    phones = "{" + " ".join(tokens) + "}"
    print("Raw Text Sequence: {}".format(text))
    print("Phoneme Sequence: {}".format(phones))
    sequence = np.array(
        text_to_sequence(
            phones, preprocess_config["preprocessing"]["text"]["text_cleaners"]
        )
    )

    return np.array(sequence), phones, tokens, word_end_token_indices


def synthesize(model, step, configs, vocoder, batchs, control_values):
    preprocess_config, model_config, train_config = configs
    pitch_control, energy_control, duration_control = control_values

    for batch in batchs:
        batch = to_device(batch, device)
        with torch.no_grad():
            # Forward
            output = model(
                *(batch[2:]),
                p_control=pitch_control,
                e_control=energy_control,
                d_control=duration_control
            )
            synth_samples(
                batch,
                output,
                vocoder,
                model_config,
                preprocess_config,
                train_config["path"]["result_path"],
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        choices=["batch", "single"],
        required=True,
        help="Synthesize a whole dataset or a single sentence",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="path to a source file with format like train.txt and val.txt, for batch mode only",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="raw text to synthesize, for single-sentence mode only",
    )
    parser.add_argument(
        "--speaker_id",
        type=int,
        default=0,
        help="speaker ID for multi-speaker synthesis, for single-sentence mode only",
    )
    parser.add_argument(
        "-p",
        "--preprocess_config",
        type=str,
        required=True,
        help="path to preprocess.yaml",
    )
    parser.add_argument(
        "-m", "--model_config", type=str, required=True, help="path to model.yaml"
    )
    parser.add_argument(
        "-t", "--train_config", type=str, required=True, help="path to train.yaml"
    )
    parser.add_argument(
        "--pitch_control",
        type=float,
        default=1.0,
        help="control the pitch of the whole utterance, larger value for higher pitch",
    )
    parser.add_argument(
        "--energy_control",
        type=float,
        default=1.0,
        help="control the energy of the whole utterance, larger value for larger volume",
    )
    parser.add_argument(
        "--duration_control",
        type=float,
        default=1.0,
        help="control the speed of the whole utterance, larger value for slower speaking rate",
    )
    args = parser.parse_args()

    # Check source texts
    if args.mode == "batch":
        assert args.source is not None and args.text is None
    if args.mode == "single":
        assert args.source is None and args.text is not None

    # Read Config
    preprocess_config = yaml.load(
        open(args.preprocess_config, "r"), Loader=yaml.FullLoader
    )
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    configs = (preprocess_config, model_config, train_config)

    # Get model
    model = get_model(args, configs, device, train=False)

    # Load vocoder
    vocoder = get_vocoder(model_config, device)

    # Preprocess texts
    if args.mode == "batch":
        # Get dataset
        dataset = TextDataset(args.source, preprocess_config)
        batchs = DataLoader(
            dataset,
            batch_size=8,
            collate_fn=dataset.collate_fn,
        )
    if args.mode == "single":
        if preprocess_config["preprocessing"]["text"]["language"] == "en":
            text_seq, phones, phone_tokens, word_ends = preprocess_english(args.text, preprocess_config)
            texts = np.array([text_seq])
        elif preprocess_config["preprocessing"]["text"]["language"] == "zh":
            text_seq, phones, phone_tokens, word_ends = preprocess_mandarin(args.text, preprocess_config)
            texts = np.array([text_seq])

        # IMPORTANT (Windows): Keep filenames short and free of characters like ':' '?' '*',
        # and avoid very long paths. Do not embed raw text/phones into basename.
        seed = (args.text + "|" + phones + "|" + str(time.time())).encode("utf-8", errors="ignore")
        uid = hashlib.sha1(seed).hexdigest()[:12]
        ids = [f"utt_{uid}"]

        # Keep full text for metadata/debugging (not used as filename).
        raw_texts = [args.text]
        speakers = np.array([args.speaker_id])
        text_lens = np.array([len(texts[0])])
        batchs = [(ids, raw_texts, speakers, texts, text_lens, max(text_lens))]

        # Write request metadata so the exporter can place word boundaries correctly.
        try:
            os.makedirs(train_config["path"]["result_path"], exist_ok=True)
            req_meta = {
                "utt_id": ids[0],
                "raw_text": args.text,
                "phonemes": phones,
                "tokens": phone_tokens,
                "word_end_token_indices": word_ends,
            }
            with open(
                os.path.join(train_config["path"]["result_path"], f"{ids[0]}.request.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(req_meta, f, ensure_ascii=False)
        except Exception:
            pass

    control_values = args.pitch_control, args.energy_control, args.duration_control

    synthesize(model, args.restore_step, configs, vocoder, batchs, control_values)
