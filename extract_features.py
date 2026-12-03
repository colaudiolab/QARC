# extract_features_avqacl_onefile.py
import json
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights

try:
    import cv2
except ImportError:
    raise ImportError("Please install opencv-python: pip install opencv-python")

try:
    from torchvggish import vggish, vggish_input
except ImportError:
    raise ImportError("Please install torchvggish: pip install torchvggish")


# -------------------------
# JSON helpers
# -------------------------
def read_json_list(json_path: Path) -> List[dict]:
    return json.loads(json_path.read_text(encoding="utf-8"))


def write_json(obj, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# -------------------------
# Matching policy: match mp4 by video_id
# -------------------------
def json_video_name_to_stem(json_video_name: str) -> str:
    # e.g. 5DwlGkFX_GQ_trimmed.mp4 -> 5DwlGkFX_GQ_trimmed
    return Path(json_video_name).stem


def json_video_name_to_video_id(json_video_name: str) -> str:
    # e.g. 5DwlGkFX_GQ_trimmed.mp4 -> 5DwlGkFX_GQ
    stem = Path(json_video_name).stem
    return stem[:-len("_trimmed")] if stem.endswith("_trimmed") else stem


def build_dataset_index_by_video_id(dataset_dir: Path) -> Dict[str, List[Path]]:
    """
    Build index: video_id -> [mp4 candidates]
    Assumption consistent with your observation:
      dataset/avqa contains mp4 named like: <video_id>_<timestamp_or_segment>.mp4
    We derive video_id for a dataset mp4 by dropping the last '_' token.
    Example:
      5DwlGkFX_GQ_000074.mp4 -> video_id = 5DwlGkFX_GQ
    """
    idx: Dict[str, List[Path]] = {}
    for p in sorted(dataset_dir.glob("*.mp4")):
        parts = p.stem.split("_")
        if len(parts) >= 2:
            vid = "_".join(parts[:-1])
        else:
            vid = p.stem
        idx.setdefault(vid, []).append(p)
    return idx


def choose_candidate(cands: List[Path]) -> Path:
    """
    Deterministic choice when multiple mp4 exist for the same video_id.
    Default: lexicographically smallest filename (stable/reproducible).
    You can later replace this with a duration-based heuristic if needed.
    """
    return sorted(cands, key=lambda x: x.name)[0]


def resolve_mp4(dataset_dir: Path,
                dataset_index: Dict[str, List[Path]],
                json_video_name: str) -> Tuple[Optional[Path], List[str]]:
    """
    Returns: (chosen_path or None, candidate_names)

    Priority:
      1) exact filename match (rare in your case)
      2) match by video_id index (recommended by you)
    """
    exact = dataset_dir / json_video_name
    if exact.exists():
        return exact, [exact.name]

    vid = json_video_name_to_video_id(json_video_name)
    cands = dataset_index.get(vid, [])
    if not cands:
        return None, []
    chosen = choose_candidate(cands)
    return chosen, [p.name for p in cands]


# -------------------------
# Feature extraction utilities
# -------------------------
def ensure_out_dirs(root: Path) -> None:
    (root / "vggish").mkdir(parents=True, exist_ok=True)
    (root / "resnet18").mkdir(parents=True, exist_ok=True)


def ffmpeg_extract_wav(mp4_path: Path, wav_path: Path, sr: int = 16000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(mp4_path),
        "-ac", "1",
        "-ar", str(sr),
        "-vn",
        str(wav_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def pad_or_truncate_2d(x: np.ndarray, target_len: int) -> np.ndarray:
    # x: (T, D)
    T, D = x.shape
    if T > target_len:
        return x[:target_len]
    if T < target_len:
        pad = np.zeros((target_len - T, D), dtype=x.dtype)
        return np.concatenate([x, pad], axis=0)
    return x


@torch.no_grad()
def extract_vggish_features(mp4_path: Path,
                           model,
                           device: torch.device,
                           Ta: int,
                           tmp_dir: Path) -> np.ndarray:
    """
    Output: (Ta, 128) float32
    """
    tmp_wav = tmp_dir / (mp4_path.stem + ".wav")
    ffmpeg_extract_wav(mp4_path, tmp_wav, sr=16000)

    # wav -> log-mel examples (CPU tensor)
    examples = vggish_input.wavfile_to_examples(str(tmp_wav))  # [N, 1, 96, 64]
    examples = examples.to(device, non_blocking=True)
    for buf in model.buffers():
        if buf.device != device:
            buf.data = buf.data.to(device)

    with torch.no_grad():
        emb = model(examples) 

    emb = emb.detach().cpu().numpy().astype(np.float32)
    emb = pad_or_truncate_2d(emb, Ta)

    try:
        tmp_wav.unlink(missing_ok=True)
    except Exception:
        pass

    return emb


def uniform_sample_indices(total: int, k: int) -> List[int]:
    if total <= 0:
        return [0] * k
    if total < k:
        idx = list(range(total)) + [total - 1] * (k - total)
        return idx
    return np.linspace(0, total - 1, k).round().astype(int).tolist()


@torch.no_grad()
def extract_resnet18_features(mp4_path: Path,
                             backbone,
                             device: torch.device,
                             Tv: int) -> np.ndarray:
    """
    Output: (Tv, 512) float32 (avgpool features)
    """
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idxs = uniform_sample_indices(total_frames, Tv)

    weights = ResNet18_Weights.IMAGENET1K_V1
    preprocess = T.Compose([
        T.ToPILImage(),
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
    ])

    feats = []
    for fi in frame_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        x = preprocess(frame).unsqueeze(0).to(device)
        f = backbone(x)  # [1,512]
        feats.append(f.squeeze(0).detach().cpu().numpy())

    cap.release()
    return np.stack(feats, axis=0).astype(np.float32)


# -------------------------
# Split processing
# -------------------------
def process_one_split(split_name: str,
                      json_path: Path,
                      dataset_dir: Path,
                      dataset_index: Dict[str, List[Path]],
                      out_root: Path,
                      log_root: Path,
                      vgg_model,
                      resnet_model,
                      device: torch.device,
                      Ta: int,
                      Tv: int,
                      tmp_dir: Path,
                      skip_existing: bool) -> None:
    if not json_path.exists():
        raise FileNotFoundError(f"{split_name} json not found: {json_path}")

    samples = read_json_list(json_path)
    ensure_out_dirs(out_root)
    log_root.mkdir(parents=True, exist_ok=True)

    missing_samples: List[dict] = []
    mapping: Dict[str, dict] = {}  # json_video_name -> {video_id, chosen_mp4, candidates}
    # de-dup extraction by json_video_name
    to_extract: Dict[str, Path] = {}

    # 1) resolve for each sample; log missing with full record
    for s in samples:
        jvn = s.get("video_name", "")
        mp4_path, cand_names = resolve_mp4(dataset_dir, dataset_index, jvn)
        if mp4_path is None:
            missing_samples.append(s)  # keep full original sample dict
            continue

        mapping[jvn] = {
            "video_id": json_video_name_to_video_id(jvn),
            "chosen_mp4": mp4_path.name,
            "candidates": cand_names,
        }
        to_extract[jvn] = mp4_path

    # 2) write logs
    missing_out = log_root / f"missing_{json_path.name}"
    mapping_out = log_root / f"resolved_mapping_{split_name.lower()}.json"
    write_json(missing_samples, missing_out)
    write_json(mapping, mapping_out)

    print(f"[{split_name}] samples={len(samples)} missing_samples={len(missing_samples)} unique_videos={len(to_extract)}")
    print(f"[{split_name}] missing json: {missing_out}")
    print(f"[{split_name}] mapping json: {mapping_out}")

    # 3) extract features
    err = 0
    for jvn, mp4_path in sorted(to_extract.items(), key=lambda x: x[0]):
        stem = json_video_name_to_stem(jvn)  # must match dataloader naming: <stem>.npy
        out_a = out_root / "vggish" / f"{stem}.npy"
        out_v = out_root / "resnet18" / f"{stem}.npy"

        if skip_existing and out_a.exists() and out_v.exists():
            continue

        try:
            a = extract_vggish_features(mp4_path, vgg_model, device, Ta, tmp_dir)
            v = extract_resnet18_features(mp4_path, resnet_model, device, Tv)
            np.save(out_a, a)
            np.save(out_v, v)
        except Exception as e:
            err += 1
            if err <= 20:
                print(f"[ERR] {jvn} -> {mp4_path.name}: {e}")

    if err > 0:
        print(f"[{split_name}] extraction errors: {err} (showed up to 20).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, default="dataset/avqa",
                    help="Folder containing mp4 files (with audio).")
    ap.add_argument("--json_dir", type=str, default="data/split_avqa/json",
                    help="Folder containing train_qa_all.json/test_qa_all.json.")
    ap.add_argument("--train_json", type=str, default="train_qa_all.json")
    ap.add_argument("--test_json", type=str, default="test_qa_all.json")
    ap.add_argument("--val_json", type=str, default="val_qa_all.json",
                help="Validation json (features will be written into test/).")
    ap.add_argument("--feature_root", type=str, default="features/split_avqa",
                    help="Will create train/ and test/ subfolders under this path.")
    ap.add_argument("--log_root", type=str, default="logs",
                    help="Where to write missing_* and resolved_mapping_* json files.")
    ap.add_argument("--num_frames", type=int, default=8,
                    help="Tv: fixed number of sampled frames per video (for batching).")
    ap.add_argument("--num_audio_tokens", type=int, default=10,
                    help="Ta: fixed number of vggish embeddings per video (for batching).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip_existing", action="store_true",
                    help="Skip extraction if both audio/visual .npy already exist.")
    ap.add_argument("--tmp_dir", type=str, default=".tmp_audio",
                    help="Temp dir for extracted wav files.")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    json_dir = Path(args.json_dir)
    feature_root = Path(args.feature_root)
    log_root = Path(args.log_root)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset_dir not found: {dataset_dir}")
    if not json_dir.exists():
        raise FileNotFoundError(f"json_dir not found: {json_dir}")

    print("Indexing dataset mp4 by video_id...")
    dataset_index = build_dataset_index_by_video_id(dataset_dir)
    print(f"Indexed {sum(len(v) for v in dataset_index.values())} mp4 files, unique video_id={len(dataset_index)}")

    device = torch.device(args.device)

    # Pretrained ResNet-18 (ImageNet) -> 512-d
    r18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    r18.fc = torch.nn.Identity()
    r18.eval().to(device)

    # Pretrained VGGish (AudioSet) -> 128-d per window
    vgg = vggish(postprocess=False)
    vgg.eval().to(device)

    # TRAIN split -> features/split_avqa/train/*
    process_one_split(
        split_name="train",
        json_path=json_dir / args.train_json,
        dataset_dir=dataset_dir,
        dataset_index=dataset_index,
        out_root=feature_root / "train",
        log_root=log_root,
        vgg_model=vgg,
        resnet_model=r18,
        device=device,
        Ta=args.num_audio_tokens,
        Tv=args.num_frames,
        tmp_dir=tmp_dir,
        skip_existing=args.skip_existing,
    )

    # VAL split -> features/split_avqa/test/*
    process_one_split(
        split_name="val",
        json_path=json_dir / args.val_json,
        dataset_dir=dataset_dir,
        dataset_index=dataset_index,
        out_root=feature_root / "test",   # ← 关键：val 写到 test 目录
        log_root=log_root,
        vgg_model=vgg,
        resnet_model=r18,
        device=device,
        Ta=args.num_audio_tokens,
        Tv=args.num_frames,
        tmp_dir=tmp_dir,
        skip_existing=args.skip_existing,
    )


    # TEST split -> features/split_avqa/test/*
    process_one_split(
        split_name="test",
        json_path=json_dir / args.test_json,
        dataset_dir=dataset_dir,
        dataset_index=dataset_index,
        out_root=feature_root / "test",
        log_root=log_root,
        vgg_model=vgg,
        resnet_model=r18,
        device=device,
        Ta=args.num_audio_tokens,
        Tv=args.num_frames,
        tmp_dir=tmp_dir,
        skip_existing=args.skip_existing,
    )

    print("Done.")


if __name__ == "__main__":
    main()
