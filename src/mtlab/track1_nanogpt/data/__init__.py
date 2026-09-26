"""Dataset preparation for Track 1.

Each subpackage here owns one char-level dataset and a ``prepare.py`` that turns
raw text into the three files the trainer expects, written into that subdir:

    train.bin   uint16 token ids for the training split
    val.bin     uint16 token ids for the validation split
    meta.pkl    {"vocab_size": int, "stoi": {char: id}, "itos": {id: char}}

Run a prepare script as a module, e.g.:
    python -m mtlab.track1_nanogpt.data.shakespeare_char.prepare
"""
