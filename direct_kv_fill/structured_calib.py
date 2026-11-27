"""Disjoint synthetic structured calibration documents for OOD covariance coverage.

Adversarial testing showed that maps calibrated solely on natural prose/code/chat
generalize cleanly to unseen multilingual text, but can under-fit high-entropy
structured formats (dense JSON tables, hex/Base64/UUID telemetry logs) at shallow
split depths. Mixing a small number of synthetic structured documents into the
closed-form ridge Gram matrix covers those token subspaces at zero runtime cost.

All keys, templates, and RNG seeds (900000+) are strictly disjoint from evaluation.
"""
from __future__ import annotations

import base64
import random
from typing import List


def _make_json_doc(rng: random.Random, n_rows: int = 420) -> str:
    env_names = ("prod-eu", "prod-us", "stage-ap", "canary-uk", "dev-ca")
    ops = ("INGEST", "COMPACT", "FLUSH", "VERIFY", "ROUTE", "ARCHIVE")
    lines = []
    for i in range(n_rows):
        h = f"{rng.getrandbits(48):012x}"
        val = rng.randint(100000, 9999999)
        lat = round(rng.uniform(0.4, 98.7), 2)
        lines.append(
            f'{{"evt":"E{rng.randint(10,99)}-{i:04d}","env":"{rng.choice(env_names)}",'
            f'"op":"{rng.choice(ops)}","hash":"{h}","seq":{val},"ms":{lat}}}\n'
        )
    return "".join(lines)


def _make_hex_b64_doc(rng: random.Random, n_rows: int = 460) -> str:
    subs = ("net", "auth", "io", "sched", "cache", "rpc")
    lines = []
    for i in range(n_rows):
        raw = bytes(rng.getrandbits(8) for _ in range(15))
        b64 = base64.b64encode(raw).decode("ascii")
        crc = f"{rng.getrandbits(32):08x}"
        tok = f"{rng.randint(100000, 999999)}"
        lines.append(f"ts={1700000000 + i * 7} sub={rng.choice(subs)} crc=0x{crc} blk={b64} ref={tok}\n")
    return "".join(lines)


def _make_csv_doc(rng: random.Random, n_rows: int = 520) -> str:
    regions = ("NORTH", "SOUTH", "EAST", "WEST", "CENTRAL")
    lines = ["item_code,region,batch_hex,qty,unit_price,checksum\n"]
    for i in range(n_rows):
        code = f"SKU-{rng.choice('JKLMNPQRST')}{rng.randint(100,999)}-{i:03d}"
        bhex = f"{rng.getrandbits(24):06x}"
        qty = rng.randint(1, 5000)
        price = f"{rng.uniform(1.5, 499.9):.2f}"
        chk = f"{rng.randint(10000, 99999)}"
        lines.append(f"{code},{rng.choice(regions)},{bhex},{qty},{price},{chk}\n")
    return "".join(lines)


def _make_kv_yaml_doc(rng: random.Random, n_blocks: int = 160) -> str:
    services = ("billing", "search", "catalog", "indexer", "gateway", "metrics")
    lines = []
    for i in range(n_blocks):
        svc = rng.choice(services)
        port = rng.randint(2000, 9999)
        key_hex = f"{rng.getrandbits(64):016x}"
        lines.append(
            f"service_{i:03d}:\n"
            f"  name: {svc}-{rng.randint(1,99)}\n"
            f"  port: {port}\n"
            f"  token_sha: {key_hex}\n"
            f"  retries: {rng.randint(1,8)}\n"
        )
    return "".join(lines)


def generate_structured_calib_texts(n_docs: int = 12, seed: int = 900000) -> List[str]:
    """Generate ``n_docs`` diverse synthetic structured texts (JSON, hex/b64, CSV, YAML)."""
    makers = (_make_json_doc, _make_hex_b64_doc, _make_csv_doc, _make_kv_yaml_doc)
    texts: List[str] = []
    for i in range(n_docs):
        rng = random.Random(seed + i * 31)
        texts.append(makers[i % len(makers)](rng))
    return texts


def build_structured_calib_docs(tok, n_docs: int = 12, doc_len: int = 12288, seed: int = 900000) -> List[List[int]]:
    """Tokenize ``n_docs`` synthetic structured calibration docs capped at ``doc_len`` tokens."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    docs: List[List[int]] = []
    for text in generate_structured_calib_texts(n_docs=n_docs, seed=seed):
        ids = tok.encode(text, add_special_tokens=False)
        # Repeat with slight suffix variation if shorter than doc_len
        while len(ids) < doc_len - len(bos):
            ids = ids + ids
        docs.append(bos + ids[: doc_len - len(bos)])
    return docs
