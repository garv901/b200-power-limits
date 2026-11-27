#!/usr/bin/env python3
"""Build the 8 x 16384-token prompts for the V4-Pro trace capture (runs on cayenne CPU, 2026-11-26).

Plain prefill: tokenizer.encode(text, add_special_tokens=False) of the raw document text, prefixed by the BOS token
(as the model sees at the start of a document), truncated to exactly 16384 tokens. No chat template.
Writes prompts/token_ids.pt (131072,) int32 prompt-major and prompts/prompts.json (sources, offsets, first chars).
"""
import hashlib, json, os, sys, urllib.request

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

SEQ = 16384
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'prompts')
TOK = sys.argv[1] if len(sys.argv) > 1 else '/scratch/garv901/v4cap/repo'
CACHE = '/scratch/garv901/v4cap/docs'

PG19_FILE = 'data/test-00000-of-00001-29a571947c0b5ccc.parquet'   # emozilla/pg19 test split (= deepmind PG-19 test)
# PG-19 test books chosen for variety (fiction, history, science, essays); picked by short_book_title.
PG19_BOOKS = None  # filled below by index after inspection (see prompts.json)

URLS = [
    ('code: CPython Objects/unicodeobject.c (v3.13.0)',
     'https://raw.githubusercontent.com/python/cpython/v3.13.0/Objects/unicodeobject.c'),
    ('code: Linux mm/page_alloc.c (v6.12)',
     'https://raw.githubusercontent.com/torvalds/linux/v6.12/mm/page_alloc.c'),
    ('technical: RFC 9110 HTTP Semantics (txt)', 'https://www.rfc-editor.org/rfc/rfc9110.txt'),
    ('technical: RFC 9000 QUIC (txt)', 'https://www.rfc-editor.org/rfc/rfc9000.txt'),
]


def fetch(url):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest())
    if not os.path.exists(p):
        urllib.request.urlretrieve(url, p)
    return open(p, encoding='utf-8').read()


def main():
    tok = AutoTokenizer.from_pretrained(TOK)
    bos = tok.bos_token_id
    t = pq.read_table(hf_hub_download('emozilla/pg19', PG19_FILE, repo_type='dataset')).to_pandas()
    want = [int(x) for x in os.environ.get('PG19_IDX', '').split(',') if x]
    if not want:
        for i, r in t.iterrows():
            print(i, r['short_book_title'], r['publication_date'], len(r['text']))
        return
    docs = []
    for i in want:
        r = t.iloc[i]
        docs.append(dict(source=f"PG-19 test (emozilla/pg19 {PG19_FILE}) row {i}: {r['short_book_title']} "
                                f"({r['publication_date']}), url {r['url']}", text=r['text']))
    for name, url in URLS:
        docs.append(dict(source=f'{name}: {url}', text=fetch(url)))
    ids, meta = [], []
    for p, d in enumerate(docs):
        enc = tok.encode(d['text'], add_special_tokens=False)
        assert len(enc) + 1 >= SEQ, (d['source'], len(enc))
        seq = [bos] + enc[:SEQ - 1]
        # character offset in the document where the last kept token ends
        end_char = len(tok.decode(enc[:SEQ - 1]))
        ids.append(torch.tensor(seq, dtype=torch.int32))
        meta.append(dict(prompt=p, source=d['source'], doc_chars=len(d['text']), doc_tokens=len(enc),
                         start_char=0, end_char_approx=end_char, bos=bos,
                         text_sha256=hashlib.sha256(d['text'].encode()).hexdigest(),
                         head=d['text'][:120]))
        print(p, len(enc), d['source'][:100])
    ids = torch.cat(ids)
    assert ids.numel() == 8 * SEQ
    os.makedirs(OUT, exist_ok=True)
    torch.save(ids, os.path.join(OUT, 'token_ids.pt'))
    json.dump(dict(seq_len=SEQ, n_seqs=8, recipe='[BOS] + tokenizer.encode(doc_text, add_special_tokens=False)[:16383], '
                   'document start (char 0), no chat template', tokenizer='deepseek-ai/DeepSeek-V4-Pro tokenizer.json',
                   prompts=meta), open(os.path.join(OUT, 'prompts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
