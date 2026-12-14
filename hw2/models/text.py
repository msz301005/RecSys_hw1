from hashlib import blake2b
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


ENCODER_URL = ('https://huggingface.co/intfloat/multilingual-e5-small/resolve/'
               '614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/')
WEIGHTS = 'model_qint8_avx512_vnni.onnx'


def encoder_file(directory, name):
    path = directory / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.part')
        with urlopen(ENCODER_URL + name, timeout=120) as source, partial.open('wb') as target:
            copyfileobj(source, target)
        partial.replace(path)
    return path


def embed_texts(texts, data_dir, cache_dir, max_length, batch_size, threads):
    fingerprint = blake2b(digest_size=12)
    fingerprint.update(f'{ENCODER_URL}:{WEIGHTS}:{max_length}:{batch_size}'.encode())
    for text in texts:
        fingerprint.update(text.encode('utf-8') + b'\x00')
    cache_dir = Path(cache_dir)
    path = cache_dir / f'{fingerprint.hexdigest()}.npy'
    if path.exists():
        return np.load(path, allow_pickle=False)

    directory = Path(data_dir) / 'encoder'
    tokenizer = Tokenizer.from_file(str(encoder_file(directory, 'tokenizer.json')))
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id('<pad>'), pad_token='<pad>')
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(encoder_file(directory, WEIGHTS), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    embeddings = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        tokens = tokenizer.encode_batch(['query: ' + text for text in batch])
        ids = np.array([token.ids for token in tokens], dtype=np.int64)
        masks = np.array([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {'input_ids': ids, 'attention_mask': masks, 'token_type_ids': np.zeros_like(ids)}
        hidden, = session.run(None, inputs)
        pooled = (hidden * masks[:, :, None].astype(np.float32)).sum(axis=1)
        pooled /= np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
        pooled[[not text for text in batch]] = 0
        embeddings[start:start + len(batch)] = pooled
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.part')
    with partial.open('wb') as file:
        np.save(file, embeddings, allow_pickle=False)
    partial.replace(path)
    return embeddings
