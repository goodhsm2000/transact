#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DIEN(가공본) 데이터셋 → TensorflowTransAct 입력 변환 + 학습/평가 스크립트
(GPU 토글 + 저장 + fp16 안전 마스크 + NaN 방지 포함)

- 데이터: uid_voc.pkl, mid_voc.pkl, cat_voc.pkl, item-info, reviews-info,
          local_train_splitByUser, local_test_splitByUser
- 모델: transact/TensorflowTransAct
- 성능: Binary Cross Entropy 학습, AUC/Accuracy 평가
- 가속: --device {auto,cpu,gpu}, --strategy {auto,mirrored,off},
        --mp {on,off}, --xla {on,off}
- 저장: 체크포인트, CSV 로그, 최종 가중치, SavedModel
"""

import os
import math
import argparse
import pickle
import json
from typing import Dict, List, Tuple, Iterator

import numpy as np
import tensorflow as tf

from transact.transact_config import TransActConfig
from transact.transact import TensorflowTransAct

# ──────────────────────────────────────────────────────────────────────────────
# [PATCH] 마스크/콜 dtype-안전 버전 (fp16에서도 NaN 방지)
# - _adjust_mask(): boolean mask 생성(1=mask, 0=keep)
# - call(): 입력 dtype에 맞춰 additive mask 구성 (fp16:-1e4, fp32:-1e9)
#   + concat_candidate_emb 분기에서 seq_len 참조 버그 수정
# ──────────────────────────────────────────────────────────────────────────────
def _adjust_mask_bool(self, mask, short_time_window_idx):
    """둘 다 bool로 받아 최종 'mask 위치 True' boolean mask 반환."""
    mask = tf.cast(mask, tf.bool)
    short_time_window_idx = tf.cast(short_time_window_idx, tf.bool)
    mask = tf.logical_or(mask, short_time_window_idx)
    # 첫 토큰은 항상 keep (전부 마스킹 방지)
    first_col = tf.zeros_like(mask[:, :1], dtype=tf.bool)
    mask = tf.concat([first_col, mask[:, 1:]], axis=1)
    return mask  # True=masked, False=keep

def _call_dtype_safe(self,
    action_type_seq: tf.Tensor,
    item_embedding_seq: tf.Tensor,
    action_time_seq: tf.Tensor,
    request_time: tf.Tensor,
    item_embedding: tf.Tensor,
):
    # step 1: get the latest N actions from sequence features
    action_type_seq = action_type_seq[:, : self.transact_config.seq_len]
    item_embedding_seq = item_embedding_seq[:, : self.transact_config.seq_len, :]
    action_time_seq = action_time_seq[:, : self.transact_config.seq_len]

    # step 2: get action embedding
    action_type_seq_lookup = self.action_type_lookup(action_type_seq)
    action_emb_tensor = self.action_emb_module(action_type_seq_lookup)

    # step 3: base mask (<=0 → pad/oov 토큰 마스킹)
    key_padding_mask = tf.math.less_equal(action_type_seq_lookup, 0)  # bool

    # time-based mask
    request_time_exp = tf.expand_dims(request_time, axis=-1)
    request_time_exp = tf.broadcast_to(request_time_exp, tf.shape(action_time_seq))

    rand_time_window_ms = tf.random.uniform(
        shape=(), minval=0,
        maxval=tf.cast(self.transact_config.time_window_ms, tf.int64),
        dtype=tf.int64
    )

    short_time_window_idx_trn = tf.math.less(
        request_time_exp - action_time_seq, rand_time_window_ms
    )
    short_time_window_idx_eval = tf.math.less(request_time_exp - action_time_seq, 0)

    # boolean mask (True=mask)
    if self.training:
        mask_bool = _adjust_mask_bool(self, key_padding_mask, short_time_window_idx_trn)
    else:
        mask_bool = _adjust_mask_bool(self, key_padding_mask, short_time_window_idx_eval)

    # step 4: concat seq embedding with action embedding and candidate embedding
    action_pin_emb = tf.concat((action_emb_tensor, item_embedding_seq), axis=2)

    if self.transact_config.concat_candidate_emb:
        item_embedding_expanded = tf.expand_dims(item_embedding, axis=1)
        item_embedding_expanded = tf.tile(
            item_embedding_expanded, multiples=[1, self.transact_config.seq_len, 1]
        )
        action_pin_emb = tf.concat((action_pin_emb, item_embedding_expanded), axis=-1)

    # dtype-aware additive attention mask
    neg = tf.constant(-1e4, action_pin_emb.dtype) if action_pin_emb.dtype == tf.float16 \
          else tf.constant(-1e9, action_pin_emb.dtype)
    attn_mask = tf.where(mask_bool, neg, tf.zeros((), action_pin_emb.dtype))  # (B, T)
    # Transformer가 [B,1,1,T] 브로드캐스트를 잘 받음
    attn_mask = attn_mask[:, tf.newaxis, tf.newaxis, :]  # (B,1,1,T)

    tfmr_out = self.transformer_encoder(
        encoder_inputs=action_pin_emb,
        attention_mask=attn_mask
    )

    # max-pool 경로 (concat_max_pool=True 가정)
    if hasattr(self, "max_pool"):
        pooled_max = self.max_pool(tfmr_out)
        pooled_out = self.out_linear(pooled_max)
        return pooled_out
    else:
        # fallback: 마지막 타임스텝
        return tfmr_out[:, -1, :]

# monkey-patch
TensorflowTransAct._adjust_mask = _adjust_mask_bool
TensorflowTransAct.call = _call_dtype_safe

# ──────────────────────────────────────────────────────────────────────────────
# 기본 하이퍼파라미터
# ──────────────────────────────────────────────────────────────────────────────
DATA_DIR = "/home/hsm/dien_tf2/script"   # ← dien 데이터 압축을 푼 경로
SEQ_LEN = 50
BATCH_SIZE = 256
EPOCHS = 1
LR = 3e-4  # fp16 안정성 위해 낮춤
# LR = 1e-3
ITEM_EMB_DIM = 32
ACTION_EMB_DIM = 8
NUM_LAYERS = 2
N_HEAD = 4
FF_DIM = 128
TIME_WINDOW_MS = 1000 * 60 * 60 * 24  # 24h
LATEST_N_EMB = 10

# ──────────────────────────────────────────────────────────────────────────────
# 유틸
# ──────────────────────────────────────────────────────────────────────────────
def load_pkl(path: str):
    return pickle.load(open(path, "rb"), encoding="latin1")

def split_hist(s: str) -> List[str]:
    if not s:
        return []
    for sep in ["\x02", "|", ",", " "]:
        if sep in s:
            return [x for x in s.split(sep) if x]
    return [s] if s else []

def pad_right(arr: List[int], L: int, pad_val: int) -> List[int]:
    if len(arr) >= L:
        return arr[:L]
    return arr + [pad_val] * (L - len(arr))

def count_lines_fast(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)

# ──────────────────────────────────────────────────────────────────────────────
# 데이터 로딩
# ──────────────────────────────────────────────────────────────────────────────
def load_vocab_and_maps(data_dir: str):
    uid_voc = load_pkl(os.path.join(data_dir, "uid_voc.pkl"))
    mid_voc = load_pkl(os.path.join(data_dir, "mid_voc.pkl"))

    ui2ts: Dict[Tuple[str, str], int] = {}
    with open(os.path.join(data_dir, "reviews-info"), "r") as f:
        for line in f:
            u, m, rating, ts = line.strip().split("\t")
            try:
                ui2ts[(u, m)] = int(ts)
            except:
                continue

    item2cat: Dict[str, str] = {}
    item_info_path = os.path.join(data_dir, "item-info")
    if os.path.exists(item_info_path):
        with open(item_info_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    m, c = parts[0], parts[1]
                    item2cat[m] = c

    return uid_voc, mid_voc, ui2ts, item2cat

def parse_split_file(path: str, ui2ts: Dict[Tuple[str, str], int], mid_voc: Dict[str, int]) -> Iterator[dict]:
    """
    local_*_splitByUser:
    label \t user \t target_item \t target_cat \t hist_items \t hist_cats [\t ...]
    """
    with open(path, "r") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            label_str, u, tgt_m, tgt_c, hist_m, hist_c = parts[:6]
            label = int(label_str)

            hist_items_raw = split_hist(hist_m)
            num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1
            OOV_ID = num_items_vocab + 1
            hist_item_ids = [mid_voc.get(m, OOV_ID) for m in hist_items_raw]

            ts_seq = []
            for m in hist_items_raw:
                ts = ui2ts.get((u, m))
                ts_seq.append(ts if ts is not None else -1)

            if any(t < 0 for t in ts_seq):
                base = 1
                ts_seq = [(base + i) if t < 0 else t for i, t in enumerate(ts_seq)]

            req_ts = ui2ts.get((u, tgt_m))
            if req_ts is None:
                req_ts = (max(ts_seq) + 1) if len(ts_seq) > 0 else 1

            tgt_item_id = mid_voc.get(tgt_m, OOV_ID)

            yield {
                "label": label,
                "hist_item_ids": hist_item_ids,
                "ts_seq": ts_seq,
                "request_time": req_ts,
                "target_item_id": tgt_item_id,
            }

# ──────────────────────────────────────────────────────────────────────────────
# tf.data (cache + shuffle(5000) + prefetch)
# ──────────────────────────────────────────────────────────────────────────────
def make_tf_dataset(split_path: str,
                    ui2ts: Dict[Tuple[str, str], int],
                    mid_voc: Dict[str, int],
                    num_items_vocab: int,
                    seq_len: int,
                    batch_size: int,
                    shuffle: bool) -> tf.data.Dataset:

    PAD_ITEM = 0
    PAD_ACT = -1  # 모델 IntegerLookup(mask_token=-1)과 일치

    def gen():
        for s in parse_split_file(split_path, ui2ts, mid_voc):
            hist_ids = pad_right(s["hist_item_ids"], seq_len, PAD_ITEM)
            ts_seq = pad_right(s["ts_seq"], seq_len, 0)

            real_len = sum(1 for x in s["hist_item_ids"][:seq_len] if x != PAD_ITEM)
            act_seq = [0]*real_len + [PAD_ACT]*(seq_len - real_len)

            ts_seq_ms = [int(t)*1000 for t in ts_seq]   # 초 → 밀리초
            req_ms    = int(s["request_time"]) * 1000

            yield {
                "item_seq_ids": np.array(hist_ids, dtype=np.int32),
                "action_type_seq": np.array(act_seq, dtype=np.int32),
                "action_time_seq": np.array(ts_seq_ms, dtype=np.int64),
                "request_time": np.int64(req_ms),
                "target_item_id": np.int32(s["target_item_id"]),
                "label": np.float32(s["label"]),
            }

    output_sig = {
        "item_seq_ids": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
        "action_type_seq": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
        "action_time_seq": tf.TensorSpec(shape=(seq_len,), dtype=tf.int64),
        "request_time": tf.TensorSpec(shape=(), dtype=tf.int64),
        "target_item_id": tf.TensorSpec(shape=(), dtype=tf.int64),
        "label": tf.TensorSpec(shape=(), dtype=tf.float32),
    }

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_sig)
    ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(5000, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

# ──────────────────────────────────────────────────────────────────────────────
# 모델 래퍼: 아이템 임베딩 + TransAct + 점수 헤드
# ──────────────────────────────────────────────────────────────────────────────
class TransActRankingModel(tf.keras.Model):
    def __init__(self, transact_config: TransActConfig, num_items_vocab: int, force_fp32_logits: bool = True):
        super().__init__()
        self.cfg = transact_config

        # PAD(0) + vocab(1..N) + OOV(N+1)
        self.item_table = tf.keras.layers.Embedding(
            input_dim=num_items_vocab + 2,
            output_dim=self.cfg.item_emb_dim,
            mask_zero=False,
            name="item_table",
        )

        self.user_encoder = TensorflowTransAct(self.cfg, training=True)

        # 혼합정밀 시 마지막 로짓층은 fp32로 두는 게 안정적
        final_dtype = "float32" if force_fp32_logits else None
        self.scorer = tf.keras.Sequential(
            [
                tf.keras.layers.Concatenate(),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dense(1, dtype=final_dtype),
            ],
            name="score_head",
        )

    def call(self, batch, training=False):
        item_seq_emb = self.item_table(batch["item_seq_ids"])        # (B,T,D)
        item_emb = self.item_table(batch["target_item_id"])          # (B,D)
        user_emb = self.user_encoder(
            action_type_seq=batch["action_type_seq"],
            item_embedding_seq=item_seq_emb,
            action_time_seq=batch["action_time_seq"],
            request_time=batch["request_time"],
            item_embedding=item_emb,
        )
        logits = self.scorer([user_emb, item_emb])
        return logits

# ──────────────────────────────────────────────────────────────────────────────
# 가속 설정 (GPU/멀티GPU/혼합정밀/XLA)
# ──────────────────────────────────────────────────────────────────────────────
def setup_accelerator(args):
    # 1) 디바이스 선택
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    # 2) GPU 조회
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass

    # 3) XLA
    if args.xla == "on":
        tf.config.optimizer.set_jit(True)

    # 4) 혼합정밀
    if args.mp == "on" and gpus:
        from tensorflow.keras import mixed_precision as mp
        mp.set_global_policy("mixed_float16")

    # 5) 분산 전략
    strategy = tf.distribute.get_strategy()
    if args.strategy == "off":
        return strategy

    if gpus and len(gpus) >= 2 and (args.strategy in ["auto", "mirrored"]):
        strategy = tf.distribute.MirroredStrategy()
    return strategy

# ──────────────────────────────────────────────────────────────────────────────
# 커스텀 메트릭/콜백
# ──────────────────────────────────────────────────────────────────────────────
class ProbAccuracy(tf.keras.metrics.BinaryAccuracy):
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_prob = tf.math.sigmoid(y_pred)
        return super().update_state(y_true, y_prob, sample_weight)

class TerminateOnNaNAndReport(tf.keras.callbacks.Callback):
    def on_train_batch_end(self, batch, logs=None):
        if logs and (np.isnan(logs.get("loss", 0)) or np.isinf(logs.get("loss", 0))):
            print("[!] NaN/Inf detected at batch", batch)
            self.model.stop_training = True

# ──────────────────────────────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--strategy", choices=["auto", "mirrored", "off"], default="auto")
    parser.add_argument("--mp", choices=["on", "off"], default="off", help="mixed precision")
    parser.add_argument("--xla", choices=["on", "off"], default="off")
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--out_dir", default="./runs/transact_dien", help="checkpoints & exports will be saved here")
    args = parser.parse_args()

    # 출력 디렉터리 준비
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir   = os.path.join(args.out_dir, "ckpts")
    log_dir    = os.path.join(args.out_dir, "logs")
    export_dir = os.path.join(args.out_dir, "export")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(export_dir, exist_ok=True)

    # 가속 설정
    strategy = setup_accelerator(args)

    # 디바이스 정보 출력
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Policy:", getattr(tf.keras.mixed_precision, "global_policy", lambda: "n/a")())

    # 데이터
    data_dir = args.data_dir
    uid_voc, mid_voc, ui2ts, item2cat = load_vocab_and_maps(data_dir)
    num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1

    train_path = os.path.join(data_dir, "local_train_splitByUser")
    test_path  = os.path.join(data_dir, "local_test_splitByUser")

    train_ds = make_tf_dataset(train_path, ui2ts, mid_voc, num_items_vocab, SEQ_LEN, args.batch_size, shuffle=True)
    test_ds  = make_tf_dataset(test_path,  ui2ts, mid_voc, num_items_vocab, SEQ_LEN, args.batch_size, shuffle=False)

    FEATURE_KEYS = ["item_seq_ids","action_type_seq","action_time_seq","request_time","target_item_id"]
    def to_xy(batch):
        x = {k: batch[k] for k in FEATURE_KEYS}
        y = tf.expand_dims(batch["label"], -1)   # (B,1)
        return x, y

    train_ds = train_ds.map(to_xy, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds  = test_ds.map(to_xy,  num_parallel_calls=tf.data.AUTOTUNE)

    # 스텝 수 (파일 라인수 기반 추정)
    train_lines = count_lines_fast(train_path)
    test_lines  = count_lines_fast(test_path)
    steps_per_epoch = max(1, math.ceil(train_lines / args.batch_size))
    val_steps       = max(1, math.ceil(test_lines  / args.batch_size))

    # TransAct 설정
    cfg = TransActConfig(
        action_vocab=[0],                # 행동 1종(view) 가정
        action_emb_dim=ACTION_EMB_DIM,
        item_emb_dim=ITEM_EMB_DIM,
        time_window_ms=TIME_WINDOW_MS,
        latest_n_emb=LATEST_N_EMB,
        seq_len=SEQ_LEN,
        num_layer=NUM_LAYERS,
        nhead=N_HEAD,
        dim_feedforward=FF_DIM,
        concat_max_pool=True,
        concat_candidate_emb=False,
    )

    # 설정 저장
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({
            "DATA_DIR": data_dir,
            "SEQ_LEN": SEQ_LEN,
            "BATCH_SIZE": args.batch_size,
            "EPOCHS": args.epochs,
            "LR": LR,
            "ITEM_EMB_DIM": ITEM_EMB_DIM,
            "ACTION_EMB_DIM": ACTION_EMB_DIM,
            "NUM_LAYERS": NUM_LAYERS,
            "N_HEAD": N_HEAD,
            "FF_DIM": FF_DIM,
            "TIME_WINDOW_MS": TIME_WINDOW_MS,
            "LATEST_N_EMB": LATEST_N_EMB,
            "steps_per_epoch": steps_per_epoch,
            "val_steps": val_steps,
            "transact_config": cfg.__dict__,
        }, f, indent=2, default=str)

    with strategy.scope():
        model = TransActRankingModel(cfg, num_items_vocab=num_items_vocab, force_fp32_logits=True)
        class AUCProb(tf.keras.metrics.AUC):
            def update_state(self, y_true, y_pred, sample_weight=None):
                return super().update_state(y_true, tf.math.sigmoid(y_pred), sample_weight)

        class ProbAccuracy(tf.keras.metrics.BinaryAccuracy):
            def update_state(self, y_true, y_pred, sample_weight=None):
                return super().update_state(y_true, tf.math.sigmoid(y_pred), sample_weight)
        opt = tf.keras.optimizers.Adam(learning_rate=LR, clipnorm=1.0)  # LR↓ + clipnorm
        loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        model.compile(optimizer=opt, loss=loss_fn, metrics=[AUCProb(name="AUC"), ProbAccuracy(name="Acc")])


    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger, TensorBoard
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "epoch{epoch:03d}-valAUC{val_AUC:.4f}.weights.h5"),
            monitor="val_AUC",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_AUC",
            mode="max",
            patience=2,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(os.path.join(log_dir, "train_log.csv")),
        TensorBoard(log_dir=log_dir, histogram_freq=0, write_graph=False),
        TerminateOnNaNAndReport(),
    ]

    # 학습
    history = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=test_ds,
        steps_per_epoch=steps_per_epoch,
        validation_steps=val_steps,
        callbacks=callbacks,
    )

    # 평가
    eval_res = model.evaluate(test_ds, steps=val_steps, return_dict=True)
    print("[EVAL]", eval_res)

    # 최종 저장
    final_weights_path = os.path.join(args.out_dir, "final.weights.h5")
    model.save_weights(final_weights_path)
    print(f"[SAVED] weights -> {final_weights_path}")

    # SavedModel 내보내기 (서빙/재사용)
    tf.saved_model.save(model, export_dir)
    print(f"[SAVED] SavedModel -> {export_dir}")

if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)
    main()
