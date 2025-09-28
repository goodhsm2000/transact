# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# 체크포인트 로드 → DIEN test split 추론 → FPS/지연 측정 스크립트
# - 학습 시 저장한 out_dir/config.json 을 읽어 동일 설정으로 모델 구성
# - --device {auto,cpu,gpu}, --mp {on,off}, --xla {on,off}
# - 체크포인트 경로 미지정 시 out_dir/ckpts/ 최신 weights.h5 또는 final.weights.h5 사용
# - 결과: 총 샘플 수, 총 소요시간, FPS(샘플/초), steps/s, 평균 지연(ms/샘플, ms/스텝)
# """

# import os
# import math
# import argparse
# import pickle
# import json
# import time
# from typing import Dict, List, Tuple, Iterator, Optional

# import numpy as np
# import tensorflow as tf

# from transact.transact_config import TransActConfig
# from transact.transact import TensorflowTransAct

# # ──────────────────────────────────────────────────────────────────────────────
# # [PATCH] 훈련 스크립트와 동일한 마스크/콜 (GPU fp16에서도 NaN 방지)
# #  - _adjust_mask(): boolean mask 생성 (True=mask, False=keep)
# #  - call(): Keras MHA 호환 boolean mask 전달(추가 음수 bias 미사용)
# # ──────────────────────────────────────────────────────────────────────────────
# def _adjust_mask_bool(self, mask, short_time_window_idx):
#     """둘 다 bool로 받아 최종 'mask 위치 True' boolean mask 반환."""
#     mask = tf.cast(mask, tf.bool)
#     short_time_window_idx = tf.cast(short_time_window_idx, tf.bool)
#     mask = tf.logical_or(mask, short_time_window_idx)
#     # 첫 토큰은 항상 keep (전부 마스킹 방지)
#     first_col = tf.zeros_like(mask[:, :1], dtype=tf.bool)
#     mask = tf.concat([first_col, mask[:, 1:]], axis=1)
#     return mask  # True=masked, False=keep

# def _call_boolean_mask(self,
#     action_type_seq: tf.Tensor,
#     item_embedding_seq: tf.Tensor,
#     action_time_seq: tf.Tensor,
#     request_time: tf.Tensor,
#     item_embedding: tf.Tensor,
# ):
#     # step 1: trim to seq_len
#     action_type_seq = action_type_seq[:, : self.transact_config.seq_len]
#     item_embedding_seq = item_embedding_seq[:, : self.transact_config.seq_len, :]
#     action_time_seq = action_time_seq[:, : self.transact_config.seq_len]

#     # step 2: action embedding
#     action_type_seq_lookup = self.action_type_lookup(action_type_seq)
#     action_emb_tensor = self.action_emb_module(action_type_seq_lookup)

#     # step 3: padding mask (<=0 → pad/oov)
#     key_padding_mask = tf.math.less_equal(action_type_seq_lookup, 0)  # bool

#     # time-based mask
#     request_time_exp = tf.expand_dims(request_time, axis=-1)
#     request_time_exp = tf.broadcast_to(request_time_exp, tf.shape(action_time_seq))

#     rand_time_window_ms = tf.random.uniform(
#         shape=(), minval=0, maxval=self.transact_config.time_window_ms, dtype=tf.int32
#     )
#     short_time_window_idx_trn = tf.math.less(
#         request_time_exp - action_time_seq, rand_time_window_ms
#     )
#     short_time_window_idx_eval = tf.math.less(request_time_exp - action_time_seq, 0)

#     # boolean mask (True=mask)
#     if self.training:
#         mask_bool = _adjust_mask_bool(self, key_padding_mask, short_time_window_idx_trn)
#     else:
#         mask_bool = _adjust_mask_bool(self, key_padding_mask, short_time_window_idx_eval)

#     # step 4: concat embeddings (+ candidate optional)
#     action_pin_emb = tf.concat((action_emb_tensor, item_embedding_seq), axis=2)

#     if self.transact_config.concat_candidate_emb:
#         item_embedding_expanded = tf.expand_dims(item_embedding, axis=1)
#         item_embedding_expanded = tf.tile(
#             item_embedding_expanded, multiples=[1, self.transact_config.seq_len, 1]
#         )
#         action_pin_emb = tf.concat((action_pin_emb, item_embedding_expanded), axis=-1)

#     # Keras MHA 호환 boolean mask: True=keep 이 되도록 반전
#     # shape: [B, 1, T_k] 또는 [B, T_q, T_k]
#     keep_mask = tf.logical_not(mask_bool)           # True=keep, False=mask
#     attention_mask = keep_mask[:, tf.newaxis, :]    # [B, 1, T]

#     tfmr_out = self.transformer_encoder(
#         encoder_inputs=action_pin_emb,
#         attention_mask=attention_mask
#     )

#     # concat_max_pool 경로
#     if hasattr(self, "max_pool"):
#         pooled_max = self.max_pool(tfmr_out)
#         pooled_out = self.out_linear(pooled_max)
#         return pooled_out
#     else:
#         return tfmr_out[:, -1, :]

# # monkey-patch into imported class
# TensorflowTransAct._adjust_mask = _adjust_mask_bool
# TensorflowTransAct.call = _call_boolean_mask

# # ──────────────────────────────────────────────────────────────────────────────
# # 전처리 유틸/데이터셋(훈련 스크립트와 동일)
# # ──────────────────────────────────────────────────────────────────────────────
# def load_pkl(path: str):
#     return pickle.load(open(path, "rb"), encoding="latin1")

# def split_hist(s: str) -> List[str]:
#     if not s:
#         return []
#     for sep in ["\x02", "|", ",", " "]:
#         if sep in s:
#             return [x for x in s.split(sep) if x]
#     return [s] if s else []

# def pad_right(arr: List[int], L: int, pad_val: int) -> List[int]:
#     if len(arr) >= L:
#         return arr[:L]
#     return arr + [pad_val] * (L - len(arr))

# def load_vocab_and_maps(data_dir: str):
#     uid_voc = load_pkl(os.path.join(data_dir, "uid_voc.pkl"))
#     mid_voc = load_pkl(os.path.join(data_dir, "mid_voc.pkl"))

#     ui2ts: Dict[Tuple[str, str], int] = {}
#     with open(os.path.join(data_dir, "reviews-info"), "r") as f:
#         for line in f:
#             u, m, rating, ts = line.strip().split("\t")
#             try:
#                 ui2ts[(u, m)] = int(ts)
#             except:
#                 continue

#     item2cat: Dict[str, str] = {}
#     item_info_path = os.path.join(data_dir, "item-info")
#     if os.path.exists(item_info_path):
#         with open(item_info_path, "r") as f:
#             for line in f:
#                 parts = line.strip().split("\t")
#                 if len(parts) >= 2:
#                     m, c = parts[0], parts[1]
#                     item2cat[m] = c

#     return uid_voc, mid_voc, ui2ts, item2cat

# def parse_split_file(path: str, ui2ts: Dict[Tuple[str, str], int], mid_voc: Dict[str, int]) -> Iterator[dict]:
#     with open(path, "r") as f:
#         for line in f:
#             parts = line.rstrip("\n").split("\t")
#             if len(parts) < 6:
#                 continue
#             label_str, u, tgt_m, tgt_c, hist_m, hist_c = parts[:6]
#             label = int(label_str)

#             hist_items_raw = split_hist(hist_m)
#             num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1
#             OOV_ID = num_items_vocab + 1
#             hist_item_ids = [mid_voc.get(m, OOV_ID) for m in hist_items_raw]

#             ts_seq = []
#             for m in hist_items_raw:
#                 ts = ui2ts.get((u, m))
#                 ts_seq.append(ts if ts is not None else -1)

#             if any(t < 0 for t in ts_seq):
#                 base = 1
#                 ts_seq = [(base + i) if t < 0 else t for i, t in enumerate(ts_seq)]

#             req_ts = ui2ts.get((u, tgt_m))
#             if req_ts is None:
#                 req_ts = (max(ts_seq) + 1) if len(ts_seq) > 0 else 1

#             tgt_item_id = mid_voc.get(tgt_m, OOV_ID)

#             yield {
#                 "label": label,
#                 "hist_item_ids": hist_item_ids,
#                 "ts_seq": ts_seq,
#                 "request_time": req_ts,
#                 "target_item_id": tgt_item_id,
#             }

# def make_tf_dataset(split_path: str,
#                     ui2ts: Dict[Tuple[str, str], int],
#                     mid_voc: Dict[str, int],
#                     num_items_vocab: int,
#                     seq_len: int,
#                     batch_size: int) -> tf.data.Dataset:
#     PAD_ITEM = 0
#     PAD_ACT = -1
#     def gen():
#         for s in parse_split_file(split_path, ui2ts, mid_voc):
#             hist_ids = pad_right(s["hist_item_ids"], seq_len, PAD_ITEM)
#             ts_seq = pad_right(s["ts_seq"], seq_len, 0)
#             real_len = sum(1 for x in s["hist_item_ids"][:seq_len] if x != PAD_ITEM)
#             act_seq = [0]*real_len + [PAD_ACT]*(seq_len - real_len)
#             ts_seq_ms = [int(t)*1000 for t in ts_seq]
#             req_ms    = int(s["request_time"]) * 1000
#             yield {
#                 "item_seq_ids": np.array(hist_ids, dtype=np.int32),
#                 "action_type_seq": np.array(act_seq, dtype=np.int32),
#                 "action_time_seq": np.array(ts_seq_ms, dtype=np.int32),
#                 "request_time": np.int32(req_ms),
#                 "target_item_id": np.int32(s["target_item_id"]),
#                 "label": np.float32(s["label"]),
#             }
#     spec = {
#         "item_seq_ids": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
#         "action_type_seq": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
#         "action_time_seq": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
#         "request_time": tf.TensorSpec(shape=(), dtype=tf.int32),
#         "target_item_id": tf.TensorSpec(shape=(), dtype=tf.int32),
#         "label": tf.TensorSpec(shape=(), dtype=tf.float32),
#     }
#     ds = tf.data.Dataset.from_generator(gen, output_signature=spec)
#     ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
#     return ds

# # ──────────────────────────────────────────────────────────────────────────────
# # 모델 래퍼(추론용): user_encoder.training=False 로 설정
# # ──────────────────────────────────────────────────────────────────────────────
# class TransActRankingModelEval(tf.keras.Model):
#     def __init__(self, transact_config: TransActConfig, num_items_vocab: int):
#         super().__init__()
#         self.cfg = transact_config
#         self.item_table = tf.keras.layers.Embedding(
#             input_dim=num_items_vocab + 2,
#             output_dim=self.cfg.item_emb_dim,
#             mask_zero=False,
#             name="item_table",
#         )
#         # eval 마스크 사용
#         self.user_encoder = TensorflowTransAct(self.cfg, training=False)
#         self.scorer = tf.keras.Sequential(
#             [
#                 tf.keras.layers.Concatenate(),
#                 tf.keras.layers.Dense(128, activation="relu"),
#                 tf.keras.layers.Dense(1, dtype="float32"),  # 항상 fp32 로짓 (안정)
#             ],
#             name="score_head",
#         )

#     def call(self, batch, training=False):
#         item_seq_emb = self.item_table(batch["item_seq_ids"])
#         item_emb = self.item_table(batch["target_item_id"])
#         user_emb = self.user_encoder(
#             action_type_seq=batch["action_type_seq"],
#             item_embedding_seq=item_seq_emb,
#             action_time_seq=batch["action_time_seq"],
#             request_time=batch["request_time"],
#             item_embedding=item_emb,
#         )
#         logits = self.scorer([user_emb, item_emb])
#         return logits

# # ──────────────────────────────────────────────────────────────────────────────
# # 디바이스/가속 설정
# # ──────────────────────────────────────────────────────────────────────────────
# def setup_runtime(device: str, mp: str, xla: str):
#     if device == "cpu":
#         os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

#     gpus = tf.config.list_physical_devices("GPU")
#     if gpus:
#         for gpu in gpus:
#             try:
#                 tf.config.experimental.set_memory_growth(gpu, True)
#             except Exception:
#                 pass

#     if xla == "on":
#         tf.config.optimizer.set_jit(True)

#     # 혼합정밀은 GPU에서만 설정(추론 FPS 비교용으로 on/off를 허용)
#     if mp == "on" and tf.config.list_physical_devices("GPU"):
#         from tensorflow.keras import mixed_precision as mp_mod
#         mp_mod.set_global_policy("mixed_float16")
#     else:
#         from tensorflow.keras import mixed_precision as mp_mod
#         mp_mod.set_global_policy("float32")

#     try:
#         from tensorflow.keras import mixed_precision as mp_mod
#         policy = mp_mod.global_policy()
#     except Exception:
#         policy = "n/a"
#     print("GPUs:", tf.config.list_physical_devices("GPU"))
#     print("Policy:", policy)

# # ──────────────────────────────────────────────────────────────────────────────
# # 체크포인트 선택
# # ──────────────────────────────────────────────────────────────────────────────
# def pick_checkpoint(out_dir: str, explicit_ckpt: Optional[str]) -> str:
#     if explicit_ckpt:
#         if not os.path.exists(explicit_ckpt):
#             raise FileNotFoundError(explicit_ckpt)
#         return explicit_ckpt
#     # 우선 final.weights.h5 가 있으면 사용
#     final_path = os.path.join(out_dir, "final.weights.h5")
#     if os.path.exists(final_path):
#         return final_path
#     # 그 다음 ckpts 디렉터리에서 최신 파일 선택
#     ckpt_dir = os.path.join(out_dir, "ckpts")
#     if os.path.isdir(ckpt_dir):
#         cands = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".weights.h5")]
#         if cands:
#             cands.sort(key=lambda p: os.path.getmtime(p))
#             return cands[-1]
#     raise FileNotFoundError("No checkpoint found (final.weights.h5 or ckpts/*.weights.h5)")

# # ──────────────────────────────────────────────────────────────────────────────
# # FPS 측정
# # ──────────────────────────────────────────────────────────────────────────────
# def batch_size_from(batch: dict) -> int:
#     t = batch["item_seq_ids"]
#     bs = t.shape[0]
#     if bs is None:
#         bs = int(tf.shape(t)[0].numpy())
#     return int(bs)

# def measure_fps(model: tf.keras.Model,
#                 infer_ds: tf.data.Dataset,
#                 warmup_batches: int,
#                 max_batches: int,
#                 use_xla: bool):
#     # tf.function 으로 추론 스텝 래핑 (선택 JIT)
#     @tf.function(jit_compile=use_xla)
#     def infer_step(x):
#         return model(x, training=False)

#     # Warm-up (JIT 컴파일/캐시)
#     wb = 0
#     for x in infer_ds:
#         _ = infer_step(x)
#         wb += 1
#         if wb >= warmup_batches:
#             break

#     # 본 측정
#     total_samples = 0
#     total_steps = 0
#     t0 = time.perf_counter()
#     for i, x in enumerate(infer_ds):
#         _ = infer_step(x)
#         total_steps += 1
#         total_samples += batch_size_from(x)
#         if max_batches > 0 and total_steps >= max_batches:
#             break
#     t1 = time.perf_counter()
#     elapsed = max(t1 - t0, 1e-9)

#     fps = total_samples / elapsed
#     sps = total_steps / elapsed
#     ms_per_sample = 1000.0 / max(fps, 1e-9)
#     ms_per_step = 1000.0 / max(sps, 1e-9)

#     return {
#         "total_samples": total_samples,
#         "total_steps": total_steps,
#         "elapsed_sec": elapsed,
#         "fps_samples_per_sec": fps,
#         "steps_per_sec": sps,
#         "avg_ms_per_sample": ms_per_sample,
#         "avg_ms_per_step": ms_per_step,
#     }

# # ──────────────────────────────────────────────────────────────────────────────
# # 메인
# # ──────────────────────────────────────────────────────────────────────────────
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--out_dir", required=True, help="훈련 결과 디렉터리 (config.json/weights 포함)")
#     parser.add_argument("--ckpt", default=None, help="명시적 체크포인트 경로(.weights.h5). 미지정 시 자동 선택")
#     parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
#     parser.add_argument("--mp", choices=["on", "off"], default="off", help="mixed precision (GPU에서만 유효)")
#     parser.add_argument("--xla", choices=["on", "off"], default="off")
#     parser.add_argument("--batch_size", type=int, default=None, help="테스트 배치크기(미지정 시 학습 config의 배치)")
#     parser.add_argument("--warmup_batches", type=int, default=10)
#     parser.add_argument("--max_batches", type=int, default=0, help="0이면 전체 test 사용")
#     args = parser.parse_args()

#     # 런타임 설정
#     setup_runtime(args.device, args.mp, args.xla)

#     # 설정/체크포인트 로드
#     cfg_path = os.path.join(args.out_dir, "config.json")
#     if not os.path.exists(cfg_path):
#         raise FileNotFoundError(cfg_path)
#     with open(cfg_path, "r") as f:
#         saved = json.load(f)

#     data_dir = saved.get("DATA_DIR")
#     seq_len = int(saved.get("SEQ_LEN"))
#     item_emb_dim = int(saved.get("ITEM_EMB_DIM"))
#     action_emb_dim = int(saved.get("ACTION_EMB_DIM"))
#     num_layers = int(saved.get("NUM_LAYERS"))
#     nhead = int(saved.get("N_HEAD"))
#     ff_dim = int(saved.get("FF_DIM"))
#     time_window_ms = int(saved.get("TIME_WINDOW_MS"))
#     latest_n_emb = int(saved.get("LATEST_N_EMB"))
#     batch_size = int(args.batch_size or saved.get("BATCH_SIZE", 256))

#     # 데이터/사전
#     uid_voc, mid_voc, ui2ts, item2cat = load_vocab_and_maps(data_dir)
#     num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1

#     test_path = os.path.join(data_dir, "local_test_splitByUser")
#     test_ds_full = make_tf_dataset(test_path, ui2ts, mid_voc, num_items_vocab, seq_len, batch_size)

#     # (x,y) -> x 로 변환
#     FEATURE_KEYS = ["item_seq_ids","action_type_seq","action_time_seq","request_time","target_item_id"]
#     test_xy = test_ds_full.map(lambda b: ({k: b[k] for k in FEATURE_KEYS}, b["label"]),
#                                num_parallel_calls=tf.data.AUTOTUNE)
#     infer_ds = test_xy.map(lambda x, y: x, num_parallel_calls=tf.data.AUTOTUNE)

#     # 모델 구성 (eval 모드 마스크)
#     tx_cfg = TransActConfig(
#         action_vocab=[0],
#         action_emb_dim=action_emb_dim,
#         item_emb_dim=item_emb_dim,
#         time_window_ms=time_window_ms,
#         latest_n_emb=latest_n_emb,
#         seq_len=seq_len,
#         num_layer=num_layers,
#         nhead=nhead,
#         dim_feedforward=ff_dim,
#         concat_max_pool=True,
#         concat_candidate_emb=False,
#     )
#     model = TransActRankingModelEval(tx_cfg, num_items_vocab=num_items_vocab)

#     # 가중치 로드
#     ckpt_path = pick_checkpoint(args.out_dir, args.ckpt)
#     # build 를 위해 샘플 배치로 1회 호출(서브클래스 모델의 가중치 shape 고정)
#     for sample_x in infer_ds.take(1):
#         _ = model(sample_x, training=False)
#     model.load_weights(ckpt_path)
#     print(f"[LOADED] {ckpt_path}")

#     # FPS 측정
#     res = measure_fps(
#         model=model,
#         infer_ds=infer_ds,
#         warmup_batches=int(args.warmup_batches),
#         max_batches=int(args.max_batches),
#         use_xla=(args.xla == "on"),
#     )

#     # 출력
#     print("=== Inference Speed (device: {}, mp: {}, xla: {}) ===".format(args.device, args.mp, args.xla))
#     print("Total samples   :", res["total_samples"])
#     print("Total steps     :", res["total_steps"])
#     print("Elapsed (sec)   :", f"{res['elapsed_sec']:.3f}")
#     print("FPS (samples/s) :", f"{res['fps_samples_per_sec']:.2f}")
#     print("Steps / sec     :", f"{res['steps_per_sec']:.2f}")
#     print("Avg ms/sample   :", f"{res['avg_ms_per_sample']:.3f}")
#     print("Avg ms/step     :", f"{res['avg_ms_per_step']:.3f}")

# if __name__ == "__main__":
#     tf.random.set_seed(42)
#     np.random.seed(42)
#     main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
체크포인트 로드 → DIEN test split 추론 → FPS/지연 측정 스크립트
- 학습 시 저장한 out_dir/config.json 을 읽어 동일 설정으로 모델 구성
- --device {auto,cpu,gpu}, --mp {on,off}, --xla {on,off}
- 체크포인트 경로 미지정 시 out_dir/ckpts/ 최신 weights.h5 또는 final.weights.h5 사용
- 결과: [speed][TAG] batches_measured=..., samples=..., total_fwd_time=...s
        - FPS (samples/sec): ...
        - Avg batch time: ... ms (p50=..., p90=..., p95=... ms)
        - Avg latency per sample: ... ms
"""

import os
import argparse
import pickle
import json
import time
from typing import Dict, List, Tuple, Iterator, Optional

import numpy as np
import tensorflow as tf

from transact.transact_config import TransActConfig
from transact.transact import TensorflowTransAct

# ──────────────────────────────────────────────────────────────────────────────
# TransAct 패치: fp16에서도 안전한 boolean mask + Keras MHA 호환 마스크
# ──────────────────────────────────────────────────────────────────────────────
def _adjust_mask_bool(self, mask, short_time_window_idx):
    mask = tf.cast(mask, tf.bool)
    short_time_window_idx = tf.cast(short_time_window_idx, tf.bool)
    mask = tf.logical_or(mask, short_time_window_idx)
    # 첫 토큰은 항상 keep (전부 마스킹 방지)
    first_col = tf.zeros_like(mask[:, :1], dtype=tf.bool)
    mask = tf.concat([first_col, mask[:, 1:]], axis=1)
    return mask  # True=masked, False=keep

def _call_boolean_mask(self,
    action_type_seq: tf.Tensor,
    item_embedding_seq: tf.Tensor,
    action_time_seq: tf.Tensor,
    request_time: tf.Tensor,
    item_embedding: tf.Tensor,
):
    # step 1: trim to seq_len
    action_type_seq = action_type_seq[:, : self.transact_config.seq_len]
    item_embedding_seq = item_embedding_seq[:, : self.transact_config.seq_len, :]
    action_time_seq = action_time_seq[:, : self.transact_config.seq_len]

    # step 2: action embedding
    action_type_seq_lookup = self.action_type_lookup(action_type_seq)
    action_emb_tensor = self.action_emb_module(action_type_seq_lookup)

    # step 3: padding mask (<=0 → pad/oov)
    key_padding_mask = tf.math.less_equal(action_type_seq_lookup, 0)  # bool

    # time-based mask
    request_time_exp = tf.expand_dims(request_time, axis=-1)
    request_time_exp = tf.broadcast_to(request_time_exp, tf.shape(action_time_seq))

    rand_time_window_ms = tf.random.uniform(
        shape=(),
        minval=tf.constant(0, dtype=action_time_seq.dtype),
        maxval=tf.cast(self.transact_config.time_window_ms, action_time_seq.dtype),
        dtype=action_time_seq.dtype,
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

    # step 4: concat embeddings (+ candidate optional)
    action_pin_emb = tf.concat((action_emb_tensor, item_embedding_seq), axis=2)

    if self.transact_config.concat_candidate_emb:
        item_embedding_expanded = tf.expand_dims(item_embedding, axis=1)
        item_embedding_expanded = tf.tile(
            item_embedding_expanded, multiples=[1, self.transact_config.seq_len, 1]
        )
        action_pin_emb = tf.concat((action_pin_emb, item_embedding_expanded), axis=-1)

    # Keras MHA 호환 boolean mask: True=keep 이 되도록 반전
    keep_mask = tf.logical_not(mask_bool)           # True=keep, False=mask
    attention_mask = keep_mask[:, tf.newaxis, :]    # [B, 1, T]

    tfmr_out = self.transformer_encoder(
        encoder_inputs=action_pin_emb,
        attention_mask=attention_mask
    )

    # concat_max_pool 경로
    if hasattr(self, "max_pool"):
        pooled_max = self.max_pool(tfmr_out)
        pooled_out = self.out_linear(pooled_max)
        return pooled_out
    else:
        return tfmr_out[:, -1, :]

# monkey-patch
TensorflowTransAct._adjust_mask = _adjust_mask_bool
TensorflowTransAct.call = _call_boolean_mask

# ──────────────────────────────────────────────────────────────────────────────
# 데이터 유틸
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

def make_tf_dataset(split_path: str,
                    ui2ts: Dict[Tuple[str, str], int],
                    mid_voc: Dict[str, int],
                    num_items_vocab: int,
                    seq_len: int,
                    batch_size: int) -> tf.data.Dataset:
    PAD_ITEM = 0
    PAD_ACT = -1
    def gen():
        for s in parse_split_file(split_path, ui2ts, mid_voc):
            hist_ids = pad_right(s["hist_item_ids"], seq_len, PAD_ITEM)
            ts_seq = pad_right(s["ts_seq"], seq_len, 0)
            real_len = sum(1 for x in s["hist_item_ids"][:seq_len] if x != PAD_ITEM)
            act_seq = [0]*real_len + [PAD_ACT]*(seq_len - real_len)
            ts_seq_ms = [int(t)*1000 for t in ts_seq]
            req_ms    = int(s["request_time"]) * 1000
            yield {
                "item_seq_ids": np.array(hist_ids, dtype=np.int32),
                "action_type_seq": np.array(act_seq, dtype=np.int32),
                "action_time_seq": np.array(ts_seq_ms, dtype=np.int64),
                "request_time": np.int64(req_ms),
                "target_item_id": np.int32(s["target_item_id"]),
                "label": np.float32(s["label"]),
            }
    spec = {
        "item_seq_ids": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
        "action_type_seq": tf.TensorSpec(shape=(seq_len,), dtype=tf.int32),
        "action_time_seq": tf.TensorSpec(shape=(seq_len,), dtype=tf.int64),
        "request_time": tf.TensorSpec(shape=(), dtype=tf.int64),
        "target_item_id": tf.TensorSpec(shape=(), dtype=tf.int32),
        "label": tf.TensorSpec(shape=(), dtype=tf.float32),
    }
    ds = tf.data.Dataset.from_generator(gen, output_signature=spec)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ──────────────────────────────────────────────────────────────────────────────
# 추론용 모델
# ──────────────────────────────────────────────────────────────────────────────
class TransActRankingModelEval(tf.keras.Model):
    def __init__(self, transact_config: TransActConfig, num_items_vocab: int):
        super().__init__()
        self.cfg = transact_config
        self.item_table = tf.keras.layers.Embedding(
            input_dim=num_items_vocab + 2,
            output_dim=self.cfg.item_emb_dim,
            mask_zero=False,
            name="item_table",
        )
        self.user_encoder = TensorflowTransAct(self.cfg, training=False)
        self.scorer = tf.keras.Sequential(
            [
                tf.keras.layers.Concatenate(),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dense(1, dtype="float32"),
            ],
            name="score_head",
        )

    def call(self, batch, training=False):
        item_seq_emb = self.item_table(batch["item_seq_ids"])
        item_emb = self.item_table(batch["target_item_id"])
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
# 런타임/디바이스
# ──────────────────────────────────────────────────────────────────────────────
def _device_summary() -> str:
    try:
        gpus = tf.config.list_physical_devices("GPU")
    except Exception:
        gpus = []
    if gpus:
        names = []
        for i, g in enumerate(gpus):
            names.append(getattr(g, "name", f"GPU:{i}"))
        return f"GPU (count={len(gpus)}): " + ", ".join(names)
    return "CPU (no visible GPU)"

def setup_runtime(device: str, mp: str, xla: str):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass

    if xla == "on":
        tf.config.optimizer.set_jit(True)

    from tensorflow.keras import mixed_precision as mp_mod
    if mp == "on" and tf.config.list_physical_devices("GPU"):
        mp_mod.set_global_policy("mixed_float16")
    else:
        mp_mod.set_global_policy("float32")

    print(f"[speed] device: {_device_summary()}")
    print(f"[speed] policy: {mp_mod.global_policy()}")

# ──────────────────────────────────────────────────────────────────────────────
# 체크포인트 선택
# ──────────────────────────────────────────────────────────────────────────────
def pick_checkpoint(out_dir: str, explicit_ckpt: Optional[str]) -> str:
    if explicit_ckpt:
        if not os.path.exists(explicit_ckpt):
            raise FileNotFoundError(explicit_ckpt)
        return explicit_ckpt
    final_path = os.path.join(out_dir, "final.weights.h5")
    if os.path.exists(final_path):
        return final_path
    ckpt_dir = os.path.join(out_dir, "ckpts")
    if os.path.isdir(ckpt_dir):
        cands = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".weights.h5")]
        if cands:
            cands.sort(key=lambda p: os.path.getmtime(p))
            return cands[-1]
    raise FileNotFoundError("No checkpoint found (final.weights.h5 or ckpts/*.weights.h5)")

# ──────────────────────────────────────────────────────────────────────────────
# 측정 루틴
# ──────────────────────────────────────────────────────────────────────────────
def batch_size_from(batch: dict) -> int:
    t = batch["item_seq_ids"]
    bs = t.shape[0]
    if bs is None:
        bs = int(tf.shape(t)[0].numpy())
    return int(bs)

def measure_fps(model: tf.keras.Model,
                infer_ds: tf.data.Dataset,
                warmup_batches: int,
                measure_batches: int,
                use_xla: bool):
    @tf.function(jit_compile=use_xla)
    def infer_step(x):
        return model(x, training=False)

    itr = iter(infer_ds)

    # warm-up
    wb = 0
    while wb < warmup_batches:
        try:
            x = next(itr)
        except StopIteration:
            break
        _ = infer_step(x)
        wb += 1

    # measure
    measured_batches = 0
    measured_samples = 0
    batch_times_ms: List[float] = []
    total_fwd_time_s = 0.0

    while (measure_batches == 0) or (measured_batches < measure_batches):
        try:
            x = next(itr)
        except StopIteration:
            break
        t0 = time.perf_counter()
        _ = infer_step(x)
        t1 = time.perf_counter()
        dt = t1 - t0
        total_fwd_time_s += dt
        batch_times_ms.append(dt * 1000.0)
        measured_batches += 1
        measured_samples += batch_size_from(x)

    # 통계
    if measured_batches > 0 and total_fwd_time_s > 0:
        fps = measured_samples / total_fwd_time_s
        sps = measured_batches / total_fwd_time_s
        per_sample_ms = 1000.0 / fps
        per_step_ms = 1000.0 / sps
        bt = np.asarray(batch_times_ms, dtype=np.float64)
        avg_batch_ms = float(bt.mean())
        p50 = float(np.percentile(bt, 50))
        p90 = float(np.percentile(bt, 90))
        p95 = float(np.percentile(bt, 95))
    else:
        fps = sps = per_sample_ms = per_step_ms = float("nan")
        avg_batch_ms = p50 = p90 = p95 = float("nan")

    return {
        "warmup_batches": wb,
        "measured_batches": measured_batches,
        "measured_samples": measured_samples,
        "total_fwd_time_s": total_fwd_time_s,
        "fps": fps,
        "avg_batch_ms": avg_batch_ms,
        "p50_ms": p50,
        "p90_ms": p90,
        "p95_ms": p95,
        "per_sample_ms": per_sample_ms,
        "per_step_ms": per_step_ms,
    }

# ──────────────────────────────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", help="훈련 결과 디렉터리 (config.json/weights 포함)", default="/home/hsm/transact/runs/transact_dien")
    ap.add_argument("--ckpt", default=None, help="명시적 체크포인트 경로(.weights.h5). 미지정 시 자동 선택")
    ap.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    ap.add_argument("--mp", choices=["on", "off"], default="off", help="mixed precision (GPU에서만 유효)")
    ap.add_argument("--xla", choices=["on", "off"], default="off")
    ap.add_argument("--batch_size", type=int, default=None, help="테스트 배치크기(미지정 시 학습 config의 배치)")
    ap.add_argument("--warmup_batches", type=int, default=10)
    ap.add_argument("--measure_batches", type=int, default=0, help="0이면 데이터 끝까지 측정")
    ap.add_argument("--speed_tag", default="TEST", help="속도 출력에 표시할 태그(예: TEST/CPU/GPU 등)")
    args = ap.parse_args()

    # 런타임
    setup_runtime(args.device, args.mp, args.xla)

    # 설정 로드
    cfg_path = os.path.join(args.out_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(cfg_path)
    with open(cfg_path, "r") as f:
        saved = json.load(f)

    data_dir = saved.get("DATA_DIR")
    seq_len = int(saved.get("SEQ_LEN"))
    item_emb_dim = int(saved.get("ITEM_EMB_DIM"))
    action_emb_dim = int(saved.get("ACTION_EMB_DIM"))
    num_layers = int(saved.get("NUM_LAYERS"))
    nhead = int(saved.get("N_HEAD"))
    ff_dim = int(saved.get("FF_DIM"))
    time_window_ms = int(saved.get("TIME_WINDOW_MS"))
    latest_n_emb = int(saved.get("LATEST_N_EMB"))
    batch_size = int(args.batch_size or saved.get("BATCH_SIZE", 256))

    # 데이터셋
    uid_voc, mid_voc, ui2ts, _ = load_vocab_and_maps(data_dir)
    num_items_vocab = max(mid_voc.values()) if len(mid_voc) > 0 else 1
    test_path = os.path.join(data_dir, "local_test_splitByUser")
    test_ds_full = make_tf_dataset(test_path, ui2ts, mid_voc, num_items_vocab, seq_len, batch_size)

    FEATURE_KEYS = ["item_seq_ids","action_type_seq","action_time_seq","request_time","target_item_id"]
    test_xy = test_ds_full.map(lambda b: ({k: b[k] for k in FEATURE_KEYS}, b["label"]),
                               num_parallel_calls=tf.data.AUTOTUNE)
    infer_ds = test_xy.map(lambda x, y: x, num_parallel_calls=tf.data.AUTOTUNE)

    # 모델 구성
    tx_cfg = TransActConfig(
        action_vocab=[0],
        action_emb_dim=action_emb_dim,
        item_emb_dim=item_emb_dim,
        time_window_ms=time_window_ms,
        latest_n_emb=latest_n_emb,
        seq_len=seq_len,
        num_layer=num_layers,
        nhead=nhead,
        dim_feedforward=ff_dim,
        concat_max_pool=True,
        concat_candidate_emb=False,
    )
    model = TransActRankingModelEval(tx_cfg, num_items_vocab=num_items_vocab)

    # 가중치 로드
    ckpt_path = pick_checkpoint(args.out_dir, args.ckpt)
    # build 고정
    for sample_x in infer_ds.take(1):
        _ = model(sample_x, training=False)
    model.load_weights(ckpt_path)
    print(f"[LOADED] {ckpt_path}")

    # 측정
    print(f"[speed] warmup_batches={args.warmup_batches}, measure_batches={args.measure_batches or 'all'}")
    res = measure_fps(
        model=model,
        infer_ds=infer_ds,
        warmup_batches=int(args.warmup_batches),
        measure_batches=int(args.measure_batches),
        use_xla=(args.xla == "on"),
    )

    # ── 너가 원하는 형식으로 출력 ─────────────────────────────────────────────
    if res["measured_batches"] > 0 and res["total_fwd_time_s"] > 0:
        print(
            f"[speed][{args.speed_tag}] batches_measured={res['measured_batches']}, "
            f"samples={res['measured_samples']}, total_fwd_time={res['total_fwd_time_s']:.3f}s\n"
            f"  - FPS (samples/sec): {res['fps']:.2f}\n"
            f"  - Avg batch time: {res['avg_batch_ms']:.2f} ms "
            f"(p50={res['p50_ms']:.2f} ms, p90={res['p90_ms']:.2f} ms, p95={res['p95_ms']:.2f} ms)\n"
            f"  - Avg latency per sample: {res['per_sample_ms']:.3f} ms"
        )
    else:
        print(f"[speed][{args.speed_tag}] Not enough measured batches after warmup.")

if __name__ == "__main__":
    tf.random.set_seed(42)
    np.random.seed(42)
    main()
