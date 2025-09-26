#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
유저 단위 지연 측정 벤치마크 (DIEN 가공본 → TransAct)
- 같은 유저로 묶어 user embedding 1회 + 후보 K개 배치 스코어링 시간 측정
- 단일 샘플(batch=1) 지연/큰 배치 처리량도 옵션으로 측정
"""

import os
import time
import json
import argparse
from typing import Dict, List, Tuple, Iterator

import numpy as np
import tensorflow as tf

from transact.transact_config import TransActConfig
from transact.transact import TensorflowTransAct

# ──────────────────────────────────────────────────────────────────────────────
# TransAct 패치: fp16 안전 boolean mask + dtype-aware additive mask
# ──────────────────────────────────────────────────────────────────────────────
def _adjust_mask_bool(self, mask, short_time_window_idx):
    mask = tf.cast(mask, tf.bool)
    short_time_window_idx = tf.cast(short_time_window_idx, tf.bool)
    mask = tf.logical_or(mask, short_time_window_idx)
    # 첫 토큰은 항상 keep
    first_col = tf.zeros_like(mask[:, :1], dtype=tf.bool)
    mask = tf.concat([first_col, mask[:, 1:]], axis=1)
    return mask

def _call_dtype_safe(self,
    action_type_seq: tf.Tensor,
    item_embedding_seq: tf.Tensor,
    action_time_seq: tf.Tensor,
    request_time: tf.Tensor,
    item_embedding: tf.Tensor,
):
    action_type_seq = action_type_seq[:, : self.transact_config.seq_len]
    item_embedding_seq = item_embedding_seq[:, : self.transact_config.seq_len, :]
    action_time_seq = action_time_seq[:, : self.transact_config.seq_len]

    action_type_seq_lookup = self.action_type_lookup(action_type_seq)
    action_emb_tensor = self.action_emb_module(action_type_seq_lookup)

    key_padding_mask = tf.math.less_equal(action_type_seq_lookup, 0)  # bool

    request_time_exp = tf.expand_dims(request_time, axis=-1)
    request_time_exp = tf.broadcast_to(request_time_exp, tf.shape(action_time_seq))

    rand_time_window_ms = tf.random.uniform(
        shape=(), minval=0, maxval=self.transact_config.time_window_ms, dtype=tf.int32
    )
    short_time_window_idx_trn = tf.math.less(
        request_time_exp - action_time_seq, rand_time_window_ms
    )
    short_time_window_idx_eval = tf.math.less(request_time_exp - action_time_seq, 0)

    if self.training:
        mask_bool = _adjust_mask_bool(self, key_padding_mask, short_time_window_idx_trn)
    else:
        mask_bool = _adjust_mask_bool(self, key_padding_mask, short_time_window_idx_eval)

    action_pin_emb = tf.concat((action_emb_tensor, item_embedding_seq), axis=2)

    if self.transact_config.concat_candidate_emb:
        item_embedding_expanded = tf.expand_dims(item_embedding, axis=1)
        item_embedding_expanded = tf.tile(
            item_embedding_expanded, multiples=[1, self.transact_config.seq_len, 1]
        )
        action_pin_emb = tf.concat((action_pin_emb, item_embedding_expanded), axis=-1)

    # dtype-aware additive mask
    neg = tf.constant(-1e4, action_pin_emb.dtype) if action_pin_emb.dtype == tf.float16 \
          else tf.constant(-1e9, action_pin_emb.dtype)
    attn_mask = tf.where(mask_bool, neg, tf.zeros((), action_pin_emb.dtype))  # (B, T)
    attn_mask = attn_mask[:, tf.newaxis, tf.newaxis, :]  # (B,1,1,T)

    tfmr_out = self.transformer_encoder(
        encoder_inputs=action_pin_emb,
        attention_mask=attn_mask
    )

    if hasattr(self, "max_pool"):
        pooled_max = self.max_pool(tfmr_out)
        pooled_out = self.out_linear(pooled_max)
        return pooled_out
    return tfmr_out[:, -1, :]

# monkey-patch
TensorflowTransAct._adjust_mask = _adjust_mask_bool
TensorflowTransAct.call = _call_dtype_safe

# ──────────────────────────────────────────────────────────────────────────────
# 가속/환경 설정
# ──────────────────────────────────────────────────────────────────────────────
def setup_accelerator(args):
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass

    if args.xla == "on":
        tf.config.optimizer.set_jit(True)
    if args.mp == "on" and gpus:
        from tensorflow.keras import mixed_precision as mp
        # 신형 GPU + TF 2.15 조합은 불안정할 수 있음. 필요시 mixed_bfloat16로 시도.
        mp.set_global_policy("mixed_float16")

    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Policy:", getattr(tf.keras.mixed_precision, "global_policy", lambda: "n/a")())

# ──────────────────────────────────────────────────────────────────────────────
# 데이터 유틸
# ──────────────────────────────────────────────────────────────────────────────
def load_pkl(path: str):
    import pickle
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

def parse_test_grouped_by_user(
    data_dir: str,
    seq_len: int,
    users_limit: int,
    cands_per_user: int,
) -> Tuple[Dict[str, dict], Dict[Tuple[str, str], int], Dict[str, int]]:
    """
    local_test_splitByUser를 읽어 user별로 묶습니다.
    - user_data[user] = {
        'hist_mids': [m1, m2, ...] (가장 긴/최신 기준으로 선택),
        'request_time': int(ms),     (최신 타깃 시각)
        'cand_mids': [target_mid1, target_mid2, ...] (최대 cands_per_user, unique)
      }
    반환: user_data, ui2ts, mid_voc
    """
    # vocab / ts 로드
    mid_voc = load_pkl(os.path.join(data_dir, "mid_voc.pkl"))
    # (user,item)->timestamp
    ui2ts: Dict[Tuple[str, str], int] = {}
    with open(os.path.join(data_dir, "reviews-info"), "r") as f:
        for line in f:
            u, m, rating, ts = line.strip().split("\t")
            try:
                ui2ts[(u, m)] = int(ts)
            except:
                continue

    test_path = os.path.join(data_dir, "local_test_splitByUser")

    user_data: Dict[str, dict] = {}
    with open(test_path, "r") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            label_str, u, tgt_m, tgt_c, hist_m, hist_c = parts[:6]

            # 후보 수 제한
            ud = user_data.get(u)
            if ud is None:
                ud = {"hist_mids": [], "request_time": 0, "cand_mids": []}
                user_data[u] = ud

            # 히스토리는 더 긴 쪽으로 업데이트(또는 최신 req_time 기준 업데이트)
            hist_items_raw = split_hist(hist_m)
            if len(hist_items_raw) > len(ud["hist_mids"]):
                ud["hist_mids"] = hist_items_raw

            # request_time 후보: (u,tgt_m) 시각
            ts = ui2ts.get((u, tgt_m))
            if ts is not None and ts > ud["request_time"]:
                ud["request_time"] = ts

            # 후보 아이템 추가
            if len(ud["cand_mids"]) < cands_per_user:
                if tgt_m not in ud["cand_mids"]:
                    ud["cand_mids"].append(tgt_m)

            # 유저 수 제한
            if users_limit > 0 and len(user_data) >= users_limit:
                # 계속 읽어도 더 긴 히스토리/최신 req_time 갱신 가능해서 완전 즉시 break는 생략
                pass

    # request_time이 없는 유저는 히스토리 최대+1로 보정
    for u, ud in user_data.items():
        if ud["request_time"] <= 0:
            if ud["hist_mids"]:
                # 히스토리의 최대 시각
                ts_list = [ui2ts.get((u, m), -1) for m in ud["hist_mids"]]
                ts_list = [(1 + i) if t < 0 else t for i, t in enumerate(ts_list)]
                ud["request_time"] = max(ts_list) + 1
            else:
                ud["request_time"] = 1

    return user_data, ui2ts, mid_voc

# ──────────────────────────────────────────────────────────────────────────────
# 모델 구성/로딩
# ──────────────────────────────────────────────────────────────────────────────
class TransActRankingModel(tf.keras.Model):
    def __init__(self, transact_config: TransActConfig, num_items_vocab: int, force_fp32_logits: bool = True):
        super().__init__()
        self.cfg = transact_config
        self.item_table = tf.keras.layers.Embedding(
            input_dim=num_items_vocab + 2,
            output_dim=self.cfg.item_emb_dim,
            mask_zero=False,
            name="item_table",
        )
        self.user_encoder = TensorflowTransAct(self.cfg, training=False)
        final_dtype = "float32" if force_fp32_logits else None
        self.scorer = tf.keras.Sequential(
            [
                tf.keras.layers.Concatenate(),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dense(1, dtype=final_dtype),
            ],
            name="score_head",
        )

    def score_candidates(self, user_emb: tf.Tensor, cand_ids: tf.Tensor):
        # user_emb: (1, D), cand_ids: (C,)
        cand_emb = self.item_table(cand_ids)  # (C, D)
        user_tiled = tf.repeat(user_emb, repeats=tf.shape(cand_emb)[0], axis=0)
        logits = self.scorer([user_tiled, cand_emb])  # (C,1)
        return logits

def load_config_and_model(out_dir: str):
    cfg_path = os.path.join(out_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(cfg_path)
    with open(cfg_path, "r") as f:
        conf = json.load(f)

    tc = conf["transact_config"]
    cfg = TransActConfig(
        action_vocab=tc.get("action_vocab", [0]),
        action_emb_dim=int(tc["action_emb_dim"]),
        item_emb_dim=int(tc["item_emb_dim"]),
        time_window_ms=int(tc["time_window_ms"]),
        latest_n_emb=int(tc["latest_n_emb"]),
        seq_len=int(tc["seq_len"]),
        num_layer=int(tc["num_layer"]),
        nhead=int(tc["nhead"]),
        dim_feedforward=int(tc["dim_feedforward"]),
        concat_max_pool=bool(tc.get("concat_max_pool", True)),
        concat_candidate_emb=bool(tc.get("concat_candidate_emb", False)),
    )

    data_dir = conf.get("DATA_DIR")
    if not data_dir or not os.path.exists(data_dir):
        raise FileNotFoundError(f"DATA_DIR not found in config.json or path missing: {data_dir}")

    # vocab 크기
    mid_voc = load_pkl(os.path.join(data_dir, "mid_voc.pkl"))
    num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1

    model = TransActRankingModel(cfg, num_items_vocab=num_items_vocab, force_fp32_logits=True)

    # 가중치 로드 (final 우선, 없으면 가장 최근 ckpt)
    weights_final = os.path.join(out_dir, "final.weights.h5")
    if os.path.exists(weights_final):
        model.load_weights(weights_final).expect_partial()
        print(f"[LOADED] {weights_final}")
    else:
        ckpt_dir = os.path.join(out_dir, "ckpts")
        if not os.path.isdir(ckpt_dir):
            raise FileNotFoundError("No weights found.")
        ckpts = sorted([os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".weights.h5")])
        if not ckpts:
            raise FileNotFoundError("No checkpoint weights found.")
        model.load_weights(ckpts[-1]).expect_partial()
        print(f"[LOADED] {ckpts[-1]}")

    return conf, model

# ──────────────────────────────────────────────────────────────────────────────
# 벤치마크
# ──────────────────────────────────────────────────────────────────────────────
def bench_user_grouped(
    model: TransActRankingModel,
    user_data: Dict[str, dict],
    ui2ts: Dict[Tuple[str, str], int],
    mid_voc: Dict[str, int],
    seq_len: int,
    cand_batch: int,
) -> None:
    PAD_ITEM = 0
    PAD_ACT = -1

    users = list(user_data.keys())
    encode_times = []
    score_times = []
    total_times = []

    # tf.function으로 감싸서 파이썬 오버헤드 감소
    @tf.function(jit_compile=False)
    def encode_once(action_type_seq, item_seq_emb, action_time_seq, request_time, item_emb_dummy):
        return model.user_encoder(
            action_type_seq=action_type_seq,
            item_embedding_seq=item_seq_emb,
            action_time_seq=action_time_seq,
            request_time=request_time,
            item_embedding=item_emb_dummy,
        )

    @tf.function(jit_compile=False)
    def score_batch(user_emb, cand_ids):
        return model.score_candidates(user_emb, cand_ids)

    # 워밍업(그래프 생성)
    if users:
        u0 = users[0]
        ud0 = user_data[u0]
        hist_ids = [mid_voc.get(m, max(mid_voc.values()) + 1) for m in ud0["hist_mids"]]
        hist_ids = pad_right(hist_ids, seq_len, PAD_ITEM)
        act_seq = [0] * min(len(ud0["hist_mids"]), seq_len) + [PAD_ACT] * (seq_len - min(len(ud0["hist_mids"]), seq_len))
        ts_seq = [ui2ts.get((u0, m), 1) for m in ud0["hist_mids"]]
        ts_seq = pad_right(ts_seq, seq_len, 0)
        ts_seq_ms = [int(t) * 1000 for t in ts_seq]
        req_ms = int(ud0["request_time"]) * 1000

        # 텐서 준비
        item_seq_emb = model.item_table(tf.constant(hist_ids, tf.int32)[tf.newaxis, :])
        action_type_seq = tf.constant(act_seq, tf.int32)[tf.newaxis, :]
        action_time_seq = tf.constant(ts_seq_ms, tf.int32)[tf.newaxis, :]
        request_time = tf.constant([req_ms], tf.int32)
        item_emb_dummy = model.item_table(tf.constant([0], tf.int32))  # concat_candidate_emb=False라 dummy

        ue = encode_once(action_type_seq, item_seq_emb, action_time_seq, request_time, item_emb_dummy)
        if ud0["cand_mids"]:
            cand_ids = [mid_voc.get(m, max(mid_voc.values()) + 1) for m in ud0["cand_mids"][:min(8, len(ud0["cand_mids"]))]]
            logits = score_batch(ue, tf.constant(cand_ids, tf.int32))

    # 본 측정
    for u in users:
        ud = user_data[u]
        # 입력 구성
        hist_ids = [mid_voc.get(m, max(mid_voc.values()) + 1) for m in ud["hist_mids"]]
        real_len = min(len(hist_ids), seq_len)
        hist_ids = pad_right(hist_ids, seq_len, PAD_ITEM)
        act_seq = [0] * real_len + [PAD_ACT] * (seq_len - real_len)
        ts_seq = [ui2ts.get((u, m), 1) for m in ud["hist_mids"]]
        ts_seq = pad_right(ts_seq, seq_len, 0)
        ts_seq_ms = [int(t) * 1000 for t in ts_seq]
        req_ms = int(ud["request_time"]) * 1000

        item_seq_emb = model.item_table(tf.constant(hist_ids, tf.int32)[tf.newaxis, :])
        action_type_seq = tf.constant(act_seq, tf.int32)[tf.newaxis, :]
        action_time_seq = tf.constant(ts_seq_ms, tf.int32)[tf.newaxis, :]
        request_time = tf.constant([req_ms], tf.int32)
        item_emb_dummy = model.item_table(tf.constant([0], tf.int32))

        # 타이밍: user encode
        t0 = time.perf_counter()
        user_emb = encode_once(action_type_seq, item_seq_emb, action_time_seq, request_time, item_emb_dummy)
        t1 = time.perf_counter()

        # 타이밍: candidate scoring (배치로 나눠서)
        cands = ud["cand_mids"]
        cand_ids_all = [mid_voc.get(m, max(mid_voc.values()) + 1) for m in cands]
        score_elapsed = 0.0
        for i in range(0, len(cand_ids_all), max(1, cand_batch)):
            cand_ids = tf.constant(cand_ids_all[i:i+max(1, cand_batch)], tf.int32)
            sb0 = time.perf_counter()
            _ = score_batch(user_emb, cand_ids)
            sb1 = time.perf_counter()
            score_elapsed += (sb1 - sb0)

        t2 = time.perf_counter()

        encode_times.append((t1 - t0) * 1000.0)
        score_times.append(score_elapsed * 1000.0)
        total_times.append((t2 - t0) * 1000.0)

    # 통계 출력
    def stats(name, arr):
        if not arr:
            print(f"{name}: n=0")
            return
        a = np.array(arr, dtype=np.float64)
        print(f"{name}: n={len(a)} | mean={a.mean():.3f} ms | median={np.median(a):.3f} ms | p95={np.percentile(a,95):.3f} ms | max={a.max():.3f} ms")

    print("\n=== Per-User Latency (user embedding + K-candidate scoring) ===")
    stats("T_user_encode", encode_times)
    stats("T_score_total", score_times)
    stats("T_total", total_times)

def bench_single_sample_latency(
    model: TransActRankingModel,
    data_dir: str,
    seq_len: int,
    samples: int,
    warmup: int,
):
    """배치=1 단일 샘플 latency. local_test_splitByUser의 앞쪽 샘플 사용."""
    # 보조: 한 줄 → 배치dict
    def line_to_batch(parts, mid_voc, ui2ts):
        _, u, tgt_m, tgt_c, hist_m, hist_c = parts[:6]
        PAD_ITEM = 0
        PAD_ACT = -1

        hist_items_raw = split_hist(hist_m)
        num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1
        OOV_ID = num_items_vocab + 1
        hist_ids = [mid_voc.get(m, OOV_ID) for m in hist_items_raw]
        real_len = min(len(hist_ids), seq_len)
        hist_ids = pad_right(hist_ids, seq_len, PAD_ITEM)
        act_seq = [0] * real_len + [PAD_ACT] * (seq_len - real_len)
        ts_seq = [ui2ts.get((u, m), 1) for m in hist_items_raw]
        ts_seq = pad_right(ts_seq, seq_len, 0)
        ts_seq_ms = [int(t) * 1000 for t in ts_seq]
        req_ts = ui2ts.get((u, tgt_m))
        if req_ts is None:
            req_ts = (max([t for t in ts_seq if t > 0]) + 1) if any(t > 0 for t in ts_seq) else 1
        req_ms = int(req_ts) * 1000
        tgt_id = mid_voc.get(tgt_m, OOV_ID)

        x = {
            "item_seq_ids": tf.constant(hist_ids, tf.int32)[tf.newaxis, :],
            "action_type_seq": tf.constant(act_seq, tf.int32)[tf.newaxis, :],
            "action_time_seq": tf.constant(ts_seq_ms, tf.int32)[tf.newaxis, :],
            "request_time": tf.constant([req_ms], tf.int32),
            "target_item_id": tf.constant([tgt_id], tf.int32),
        }
        return x

    # tf.function 래핑
    @tf.function(jit_compile=False)
    def full_forward(x):
        item_seq_emb = model.item_table(x["item_seq_ids"])
        item_emb = model.item_table(x["target_item_id"])
        user_emb = model.user_encoder(
            action_type_seq=x["action_type_seq"],
            item_embedding_seq=item_seq_emb,
            action_time_seq=x["action_time_seq"],
            request_time=x["request_time"],
            item_embedding=item_emb,
        )
        logits = model.scorer([user_emb, item_emb])
        return logits

    # 로드
    mid_voc = load_pkl(os.path.join(data_dir, "mid_voc.pkl"))
    ui2ts: Dict[Tuple[str, str], int] = {}
    with open(os.path.join(data_dir, "reviews-info"), "r") as f:
        for line in f:
            u, m, rating, ts = line.strip().split("\t")
            try:
                ui2ts[(u, m)] = int(ts)
            except:
                continue

    test_path = os.path.join(data_dir, "local_test_splitByUser")
    lines = []
    with open(test_path, "r") as f:
        for i, line in enumerate(f):
            if i >= warmup + samples:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 6:
                lines.append(parts)

    # 워밍업
    for parts in lines[:warmup]:
        x = line_to_batch(parts, mid_voc, ui2ts)
        _ = full_forward(x)

    # 측정
    times = []
    for parts in lines[warmup:warmup+samples]:
        x = line_to_batch(parts, mid_voc, ui2ts)
        t0 = time.perf_counter()
        _ = full_forward(x)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    if times:
        a = np.array(times, dtype=np.float64)
        print("\n=== Single-Sample Latency (batch=1, full pipeline) ===")
        print(f"n={len(a)} | mean={a.mean():.3f} ms | median={np.median(a):.3f} ms | p95={np.percentile(a,95):.3f} ms | max={a.max():.3f} ms")
    else:
        print("\n[WARN] No samples measured for single-sample latency.")

# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True, help="training output dir containing config.json & weights")
    ap.add_argument("--device", choices=["auto","cpu","gpu"], default="auto")
    ap.add_argument("--mp", choices=["on","off"], default="off")
    ap.add_argument("--xla", choices=["on","off"], default="off")

    ap.add_argument("--users", type=int, default=50, help="number of users to benchmark (grouped)")
    ap.add_argument("--cands_per_user", type=int, default=200, help="candidate items per user")
    ap.add_argument("--cand_batch", type=int, default=128, help="batch size for scoring candidates per user")

    ap.add_argument("--latency_samples", type=int, default=0, help="also measure single-sample latency for N samples (batch=1)")
    ap.add_argument("--latency_warmup", type=int, default=50, help="warmup samples for single-sample latency")

    args = ap.parse_args()

    setup_accelerator(args)
    conf, model = load_config_and_model(args.out_dir)

    data_dir = conf["DATA_DIR"]
    seq_len = int(conf["SEQ_LEN"])

    # 유저 단위 벤치
    print("\n[LOAD] Grouped-by-user test set...")
    user_data, ui2ts, mid_voc = parse_test_grouped_by_user(
        data_dir=data_dir,
        seq_len=seq_len,
        users_limit=args.users,
        cands_per_user=args.cands_per_user,
    )
    print(f"Users prepared: {len(user_data)} (each with up to {args.cands_per_user} candidates)")
    bench_user_grouped(model, user_data, ui2ts, mid_voc, seq_len, cand_batch=args.cand_batch)

    # 단일 샘플 지연 (옵션)
    if args.latency_samples > 0:
        bench_single_sample_latency(
            model=model,
            data_dir=data_dir,
            seq_len=seq_len,
            samples=args.latency_samples,
            warmup=args.latency_warmup,
        )

if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)
    main()
