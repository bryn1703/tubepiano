#!/usr/bin/env python3
"""
TubePiano - 실제 유튜브 오디오 추출 및 피아노 다성음 채보 백엔드 서버

실행 방법:
    pip install -r requirements.txt
    python3 server.py

실행 후:
    - 브라우저 또는 같은 Wi-Fi의 아이패드 Safari에서 http://<PC-IP>:8000 접속
    - 또는 tubepiano.html에서 서버 주소를 http://localhost:8000 으로 연결
"""

import math
import os
import re
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 선택적 라이브러리 가용성 체크
# ---------------------------------------------------------------------------
def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_YT_DLP = _has_module("yt_dlp")
HAS_NUMPY = _has_module("numpy")
HAS_SCIPY = _has_module("scipy")
HAS_LIBROSA = _has_module("librosa")
HAS_PIANO_AI = _has_module("piano_transcription_inference") and _has_module("torch")
HAS_BASIC_PITCH = _has_module("basic_pitch")
HAS_AV = _has_module("av")
HAS_FFMPEG = shutil.which("ffmpeg") is not None

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "index.html"
LEGACY_HTML_FILE = BASE_DIR / "tubepiano.html"
CATALOG_FILE = BASE_DIR / "songs.json"

# 풀 88건반 피아노 범위: A0 (MIDI 21) ~ C8 (MIDI 108)
MIN_PLAYABLE_MIDI = 21
MAX_PLAYABLE_MIDI = 108
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

app = FastAPI(title="TubePiano AI Transcription Server", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class YouTubeTranscribeRequest(BaseModel):
    url: str
    title: Optional[str] = ""
    difficulty: str = "보통"
    max_duration: int = 240  # 최대 4분 기본 분석 (긴 영상 타임아웃 방지)


# ---------------------------------------------------------------------------
# MIDI / 음계 유틸리티
# ---------------------------------------------------------------------------
def midi_to_note_name(midi: int) -> str:
    octave = (midi // 12) - 1
    name = NOTE_NAMES[midi % 12]
    return f"{name}{octave}"


def fold_midi_to_playable(midi: int, prefer_hand: Optional[str] = None) -> int:
    """풀 88건반(A0~C8, MIDI 21~108) 범위로 원음 그대로 유지 (옥타브 접기 없음)."""
    m = int(round(midi))
    return max(MIN_PLAYABLE_MIDI, min(MAX_PLAYABLE_MIDI, m))


def extract_youtube_id(url: str) -> Optional[str]:
    pattern = r"(?:youtu\.be/|youtube\.com/(?:watch\?.*v=|embed/|shorts/|v/))([A-Za-z0-9_-]{11})"
    m = re.search(pattern, url or "")
    return m.group(1) if m else None


def get_active_engine_name() -> str:
    if HAS_PIANO_AI:
        return "ByteDance Piano AI (F1 96.8%)"
    if HAS_BASIC_PITCH:
        return "basic-pitch (Spotify AI)"
    if HAS_LIBROSA and HAS_NUMPY:
        return "librosa CQT 다성음 분석"
    if HAS_NUMPY and HAS_SCIPY:
        return "scipy/numpy 다성음 분석"
    return "미설치 (requirements.txt 설치 필요)"


# ---------------------------------------------------------------------------
# 오디오 로드 및 유튜브 오디오 추출
# ---------------------------------------------------------------------------
def decode_audio_to_mono_pcm(audio_path: str, target_sr: int = 22050, max_sec: int = 240):
    """오디오 파일(mp3/wav/m4a/webm 등)을 mono float32 numpy 배열로 디코딩."""
    if not HAS_NUMPY:
        raise RuntimeError("numpy가 설치되어 있지 않습니다. `pip install -r requirements.txt`를 실행해 주세요.")

    import numpy as np

    # 1순위: librosa (soundfile/audioread 사용)
    if HAS_LIBROSA:
        try:
            import librosa

            y, sr = librosa.load(audio_path, sr=target_sr, mono=True, duration=float(max_sec))
            return y.astype(np.float32), int(sr)
        except Exception:
            pass

    # 2순위: PyAV (ffmpeg 바이너리 없이도 webm/m4a/mp3/opus 디코딩 가능!)
    if HAS_AV:
        import av

        container = av.open(audio_path)
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError("오디오 스트림을 찾을 수 없습니다.")
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=target_sr
        )
        chunks = []
        total_samples = 0
        max_samples = target_sr * max_sec
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32))
                total_samples += len(arr)
                if total_samples >= max_samples:
                    break
            if total_samples >= max_samples:
                break
        container.close()
        if not chunks:
            raise RuntimeError("오디오 디코딩 결과가 비어 있습니다.")
        y = np.concatenate(chunks)[:max_samples]
        return y, target_sr

    # 3순위: 표준 wave (WAV 파일인 경우)
    import wave

    with wave.open(audio_path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = min(wf.getnframes(), sr * max_sec)
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise RuntimeError("이 오디오 포맷을 디코딩하려면 librosa 또는 av/ffmpeg가 필요합니다.")
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return data, sr


def download_youtube_audio(url: str, tmp_dir: str) -> Tuple[str, Dict[str, Any]]:
    """yt-dlp로 유튜브 영상의 실제 오디오와 제목 메타데이터를 추출."""
    if not HAS_YT_DLP:
        raise HTTPException(
            status_code=503,
            detail="서버에 yt-dlp가 설치되어 있지 않습니다. `pip install -r requirements.txt`를 실행해 주세요.",
        )

    import yt_dlp

    out_tmpl = os.path.join(tmp_dir, "audio.%(ext)s")
    ydl_opts: Dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "cachedir": False,
    }
    if HAS_FFMPEG:
        ydl_opts["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ]

    client_attempts = [None, ["android"], ["ios"], ["tv_embedded"]]
    last_exc = None
    info = None
    for clients in client_attempts:
        opts = dict(ydl_opts)
        if clients is not None:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            break
        except Exception as exc:
            last_exc = exc
            # 부분 다운로드 파일 정리 후 다음 클라이언트 재시도
            for leftover in Path(tmp_dir).glob("audio.*"):
                try:
                    leftover.unlink()
                except Exception:
                    pass
    if info is None:
        raise HTTPException(
            status_code=400,
            detail=f"유튜브 오디오 추출에 실패했습니다: {last_exc}",
        ) from last_exc

    # 다운로드된 실제 파일 찾기
    candidates = sorted(Path(tmp_dir).glob("audio.*"))
    if not candidates:
        raise HTTPException(status_code=500, detail="추출된 오디오 파일을 찾을 수 없습니다.")

    # wav가 있으면 우선 사용
    audio_file = next((str(p) for p in candidates if p.suffix.lower() == ".wav"), str(candidates[0]))
    meta = {
        "title": info.get("title") or "",
        "youtubeId": info.get("id") or extract_youtube_id(url) or "",
        "duration": float(info.get("duration") or 0),
        "uploader": info.get("uploader") or "",
    }
    return audio_file, meta


# ---------------------------------------------------------------------------
# 실제 피아노 다성음 채보 엔진 (1순위: ByteDance Piano AI, 2순위: Basic Pitch, 3순위: Librosa CQT)
# ---------------------------------------------------------------------------
_PIANO_AI_TRANSCRIPTOR = None


def transcribe_with_bytedance_ai(audio_path: str, max_duration: int = 360) -> List[Dict[str, Any]]:
    """ByteDance High-Resolution Piano Transcription (Kong et al.) 딥러닝 피아노 전용 모델."""
    global _PIANO_AI_TRANSCRIPTOR
    import urllib.request
    import torch
    from piano_transcription_inference import PianoTranscription, sample_rate as PIANO_AI_SR

    ckpt_dir = Path.home() / "piano_transcription_inference_data"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "note_F1=0.9677_pedal_F1=0.9186.pth"
    if not ckpt_path.exists() or ckpt_path.stat().st_size < 160_000_000:
        zenodo_url = "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
        urllib.request.urlretrieve(zenodo_url, str(ckpt_path))

    if _PIANO_AI_TRANSCRIPTOR is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        orig_torch_load = torch.load

        def _compat_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_torch_load(*args, **kwargs)

        torch.load = _compat_torch_load
        try:
            _PIANO_AI_TRANSCRIPTOR = PianoTranscription(
                device=device, checkpoint_path=str(ckpt_path)
            )
        finally:
            torch.load = orig_torch_load

    # 16kHz 모노 오디오 디코딩 (PyAV/librosa 활용)
    y, _ = decode_audio_to_mono_pcm(audio_path, target_sr=PIANO_AI_SR, max_sec=max_duration)
    result = _PIANO_AI_TRANSCRIPTOR.transcribe(y, midi_path=None)
    note_events = result.get("est_note_events", [])

    raw_notes: List[Dict[str, Any]] = []
    for ev in note_events:
        onset = float(ev["onset_time"])
        offset = float(ev["offset_time"])
        dur = offset - onset
        if dur < 0.035:
            continue
        vel = float(ev.get("velocity", 80)) / 127.0
        raw_notes.append(
            {
                "midi": int(round(ev["midi_note"])),
                "start": onset,
                "duration": dur,
                "velocity": max(0.05, min(1.0, vel)),
            }
        )
    return raw_notes


def transcribe_with_basic_pitch(audio_path: str) -> List[Dict[str, Any]]:
    """Spotify Basic Pitch 신경망 모델로 고정밀 다성음 피아노 음표 추출."""
    from basic_pitch.inference import predict

    _, _, note_events = predict(
        audio_path,
        onset_threshold=0.5,
        frame_threshold=0.35,
        minimum_note_length=70.0,  # ms
        minimum_frequency=65.4,    # C2
        maximum_frequency=2093.0,  # C7
    )
    raw_notes = []
    for start_s, end_s, pitch_midi, amp, _ in note_events:
        dur = float(end_s) - float(start_s)
        if dur < 0.06:
            continue
        raw_notes.append(
            {
                "midi": int(round(pitch_midi)),
                "start": float(start_s),
                "duration": dur,
                "velocity": float(amp),
            }
        )
    return raw_notes


def transcribe_with_cqt(y, sr: int) -> Tuple[List[Dict[str, Any]], float]:
    """
    Librosa CQT(또는 SciPy/NumPy 필터뱅크) 기반 실제 다성음 피아노 채보 엔진.
    - C2(MIDI 36) ~ C7(MIDI 96) 61개 반음 전체 스펙트럼 분석
    - 배음(2배음 +12, 3배음 +19, 4배음 +24) 억제 필터로 유령 옥타브 오인식 제거
    - 양의 스펙트럼 플럭스(onset) 기반 타건 시점 검출 + 에너지 감쇠 추적
    """
    import numpy as np

    if len(y) < sr * 0.5:
        return [], 100.0

    # 정규화
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak

    hop_length = 512  # ~23.2ms @ 22050Hz
    n_bins = 60       # C2 (MIDI 36) ~ B6 (MIDI 95)
    min_midi = 36

    if HAS_LIBROSA:
        import librosa

        # 피아노 타건(percussive) + 선율(harmonic) 분리를 통해 드럼/잡음 억제
        y_harm = librosa.effects.harmonic(y, margin=2.0)
        cqt = np.abs(
            librosa.cqt(
                y_harm,
                sr=sr,
                hop_length=hop_length,
                fmin=librosa.midi_to_hz(min_midi),
                n_bins=n_bins,
                bins_per_octave=12,
            )
        )
        # 템포(BPM) 추정
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
        tempo_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
        bpm = float(tempo_arr[0]) if len(tempo_arr) else 100.0
    else:
        # Librosa가 없을 때 NumPy 직접 반음 필터뱅크 (STFT 기반)
        n_fft = 4096
        window = np.hanning(n_fft).astype(np.float32)
        n_frames = max(1, 1 + (len(y) - n_fft) // hop_length)
        cqt = np.zeros((n_bins, n_frames), dtype=np.float32)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        bin_indices = []
        for b in range(n_bins):
            f0 = 440.0 * (2.0 ** ((min_midi + b - 69) / 12.0))
            idx = int(np.argmin(np.abs(freqs - f0)))
            bin_indices.append((max(1, idx - 1), min(len(freqs) - 1, idx + 1)))
        for t in range(n_frames):
            seg = y[t * hop_length : t * hop_length + n_fft] * window
            mag = np.abs(np.fft.rfft(seg))
            for b, (lo, hi) in enumerate(bin_indices):
                cqt[b, t] = float(np.max(mag[lo : hi + 1]))
        bpm = 100.0

    # BPM을 현실적인 피아노 범위(65 ~ 165)로 보정
    while bpm < 65:
        bpm *= 2.0
    while bpm > 165:
        bpm /= 2.0

    # 선형 진폭 공간에서 배음 억제(Harmonic Suppression):
    # 로그 압축 전에 선형 진폭에서 차감해야 실제 동시 옥타브(예: C3+C4)는 보존하고
    # 저음의 단순 배음(+12, +19, +24 반음)만 정확히 제거할 수 있음
    clean_lin = cqt.copy()
    for b in range(n_bins):
        if b >= 12:
            clean_lin[b] = np.maximum(0.0, clean_lin[b] - 0.50 * cqt[b - 12])
        if b >= 19:
            clean_lin[b] = np.maximum(0.0, clean_lin[b] - 0.28 * cqt[b - 19])
        if b >= 24:
            clean_lin[b] = np.maximum(0.0, clean_lin[b] - 0.18 * cqt[b - 24])

    # 로그 스케일 압축
    clean = np.log1p(clean_lin * 18.0)
    frame_sec = hop_length / float(sr)
    n_frames = clean.shape[1]

    # 전역 동적 임계값 계산
    nonzero = clean[clean > 0.05]
    if len(nonzero) == 0:
        return [], bpm
    p75 = float(np.percentile(nonzero, 75))
    p95 = float(np.percentile(nonzero, 95))
    onset_thresh = max(0.28, p75 * 0.95)
    sustain_thresh = onset_thresh * 0.45

    # 양의 스펙트럼 차분(타건 순간 강조)
    diff = np.zeros_like(clean)
    diff[:, 1:] = np.maximum(0.0, clean[:, 1:] - clean[:, :-1])

    # 프레임별 국소 피크만 유지 (인접 반음 번짐 제거)
    local_peak = np.zeros_like(clean, dtype=bool)
    for b in range(n_bins):
        left = clean[b - 1] if b > 0 else -1.0
        right = clean[b + 1] if b < n_bins - 1 else -1.0
        local_peak[b] = (clean[b] >= left) & (clean[b] >= right) & (clean[b] >= onset_thresh)

    raw_notes: List[Dict[str, Any]] = []
    min_note_frames = max(3, int(round(0.08 / frame_sec)))
    max_note_frames = int(round(3.5 / frame_sec))

    for b in range(n_bins):
        midi_pitch = min_midi + b
        t = 1
        while t < n_frames - 1:
            is_attack = (
                local_peak[b, t]
                and diff[b, t] >= onset_thresh * 0.28
                and (clean[b, t] >= clean[b, t - 1])
            )
            if not is_attack:
                t += 1
                continue

            start_frame = t
            peak_val = float(clean[b, t])
            t += 1
            # 노트 유지(sustain) 추적: 에너지가 유지 임계 아래로 떨어지거나 재타건이 나오면 종료
            while t < n_frames - 1 and (t - start_frame) < max_note_frames:
                if clean[b, t] < max(sustain_thresh, peak_val * 0.35):
                    break
                # 같은 음이 새로 세게 다시 타건된 경우 노트 분리
                if (
                    (t - start_frame) >= min_note_frames
                    and diff[b, t] >= onset_thresh * 0.42
                    and clean[b, t] > clean[b, t - 1] * 1.18
                ):
                    break
                if clean[b, t] > peak_val:
                    peak_val = float(clean[b, t])
                t += 1

            dur_frames = t - start_frame
            if dur_frames >= min_note_frames:
                raw_notes.append(
                    {
                        "midi": midi_pitch,
                        "start": start_frame * frame_sec,
                        "duration": dur_frames * frame_sec,
                        "velocity": min(1.0, peak_val / max(p95, 1e-3)),
                    }
                )

    return raw_notes, bpm


# ---------------------------------------------------------------------------
# 왼손/오른손 분리, 난이도 정제, 마디(Measure) 생성
# ---------------------------------------------------------------------------
def build_tubepiano_song_from_raw_notes(
    raw_notes: List[Dict[str, Any]],
    *,
    title: str,
    difficulty: str,
    bpm: float,
    youtube_url: str = "",
    youtube_id: str = "",
    source: str = "youtube-ai",
    engine: str = "",
) -> Dict[str, Any]:
    if not raw_notes:
        raise HTTPException(
            status_code=422,
            detail="오디오에서 피아노 음표를 충분히 검출하지 못했습니다. 피아노 소리가 뚜렷한 구간이나 영상을 사용해 주세요.",
        )

    # 1) 시작 시간 정렬 및 미세 중복 제거
    notes_sorted = sorted(raw_notes, key=lambda x: (x["start"], -x["velocity"]))

    # 첫 노트 앞의 과도한 무음은 1.2초 리드인으로 정리 (영상 싱크용 offset 보존)
    first_note_time = notes_sorted[0]["start"]
    lead_in_shift = 0.0
    if first_note_time > 2.5 and not youtube_id:
        lead_in_shift = first_note_time - 1.2

    # 2) 동시 발음 그룹화(35ms 윈도우) -> 난이도별 정제 + 지능형 왼손/오른손 분리 (풀 88건반)
    diff_cfg = {
        "쉬움": {"min_dur": 0.09, "min_vel": 0.20, "max_rh": 2, "max_lh": 2},
        "보통": {"min_dur": 0.045, "min_vel": 0.12, "max_rh": 4, "max_lh": 3},
        "어려움": {"min_dur": 0.035, "min_vel": 0.07, "max_rh": 5, "max_lh": 4},
    }.get(difficulty, {"min_dur": 0.045, "min_vel": 0.12, "max_rh": 4, "max_lh": 3})

    # 에너지 기준 필터링
    filtered = [
        n
        for n in notes_sorted
        if n["duration"] >= diff_cfg["min_dur"] and n["velocity"] >= diff_cfg["min_vel"]
    ]
    if len(filtered) < 8:
        # 음량이 작은 영상일 경우 임계값 완화
        filtered = [n for n in notes_sorted if n["duration"] >= 0.045]

    # 35ms 단위로 화음 클러스터 생성 (빠른 16분음표 아르페지오 보존)
    clusters: List[List[Dict[str, Any]]] = []
    for n in filtered:
        if not clusters or (n["start"] - clusters[-1][0]["start"]) > 0.035:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    # 중간 도(C4 = MIDI 60) 기준 적응형 왼손/오른손 분리 (C4는 오른손 기본)
    all_midis = sorted(n["midi"] for n in filtered)
    median_midi = all_midis[len(all_midis) // 2]
    split_point = max(57, min(61, int(round(median_midi - 1))))

    final_notes: List[Dict[str, Any]] = []
    note_id = 1
    last_time_by_pitch: Dict[int, float] = {}

    for cluster in clusters:
        # 같은 음 중복 제거 (가장 강한 것 유지)
        by_midi: Dict[int, Dict[str, Any]] = {}
        for n in cluster:
            m = n["midi"]
            if m not in by_midi or n["velocity"] > by_midi[m]["velocity"]:
                by_midi[m] = n
        uniq = sorted(by_midi.values(), key=lambda x: x["midi"])

        lh_cand = [n for n in uniq if n["midi"] < split_point]
        rh_cand = [n for n in uniq if n["midi"] >= split_point]

        # 화음이 모두 한쪽에 몰려있고 간격이 넓으면(>= 10반음) 최저음을 왼손으로 분리
        if not lh_cand and len(rh_cand) >= 2 and (rh_cand[-1]["midi"] - rh_cand[0]["midi"]) >= 10:
            lh_cand = [rh_cand[0]]
            rh_cand = rh_cand[1:]

        # 오른손: 멜로디(가장 높은 음) 우선 선택
        rh_selected = sorted(
            rh_cand, key=lambda x: (x["midi"] * 0.02 + x["velocity"]), reverse=True
        )[: diff_cfg["max_rh"]]

        # 왼손: 베이스(가장 낮은 음) 우선 선택
        lh_selected = sorted(
            lh_cand, key=lambda x: (-x["midi"] * 0.02 + x["velocity"]), reverse=True
        )[: diff_cfg["max_lh"]]

        for hand, group in (("RH", rh_selected), ("LH", lh_selected)):
            for n in group:
                playable_midi = fold_midi_to_playable(n["midi"], prefer_hand=hand)
                start_t = max(0.2, n["start"] - lead_in_shift)
                # 동일 건반 55ms 이내 중복 잡음만 방지 (빠른 연타 보존)
                prev_t = last_time_by_pitch.get(playable_midi, -1.0)
                if start_t - prev_t < 0.055:
                    continue
                last_time_by_pitch[playable_midi] = start_t

                dur_t = max(0.08, min(3.2, n["duration"]))
                final_notes.append(
                    {
                        "id": note_id,
                        "note": midi_to_note_name(playable_midi),
                        "start": round(start_t, 3),
                        "duration": round(dur_t, 3),
                        "hand": hand,
                        "measure": 1,
                    }
                )
                note_id += 1

    final_notes.sort(key=lambda x: x["start"])
    if not final_notes:
        raise HTTPException(status_code=422, detail="변환 가능한 노트를 찾지 못했습니다.")

    # 3) 마디(Measure) 그리드 생성
    bpm_clean = max(60, min(170, int(round(bpm))))
    measure_dur = (60.0 / bpm_clean) * 4.0  # 4/4 박자 기준
    last_end = max(n["start"] + n["duration"] for n in final_notes)
    first_start = final_notes[0]["start"]

    measures = []
    m_num = 1
    cursor = max(0.0, first_start - 0.05)
    while cursor < last_end:
        m_end = cursor + measure_dur
        measures.append(
            {
                "number": m_num,
                "label": f"{m_num}마디",
                "start": round(cursor, 3),
                "end": round(m_end, 3),
            }
        )
        cursor = m_end
        m_num += 1

    for n in final_notes:
        m_idx = int((n["start"] - measures[0]["start"]) // measure_dur) + 1
        n["measure"] = max(1, min(len(measures), m_idx))

    return {
        "id": f"ai_{int(time.time() * 1000)}",
        "title": title or "AI 채보 피아노 악보",
        "difficulty": difficulty,
        "bpm": bpm_clean,
        "addedDate": time.strftime("%Y-%m-%d"),
        "color": "rose" if youtube_id else "violet",
        "icon": "🎬" if youtube_id else "🎧",
        "isCustom": True,
        "source": source,
        "engine": engine,
        "youtubeUrl": youtube_url,
        "youtubeId": youtube_id,
        "videoOffset": 0.0,
        "totalDuration": round(last_end + 1.5, 3),
        "measures": measures,
        "notes": final_notes,
    }


def run_transcription_pipeline(audio_path: str, max_duration: int = 240) -> Tuple[List[Dict[str, Any]], float, str]:
    """가용한 최상위 엔진으로 오디오 파일에서 실제 음표와 BPM을 추출."""
    if HAS_PIANO_AI:
        try:
            raw_notes = transcribe_with_bytedance_ai(audio_path, max_duration=max_duration)
            bpm = 100.0
            if HAS_LIBROSA:
                try:
                    import librosa

                    y, sr = decode_audio_to_mono_pcm(audio_path, target_sr=22050, max_sec=min(max_duration, 90))
                    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
                    t_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
                    if len(t_arr):
                        bpm = float(t_arr[0])
                except Exception:
                    pass
            return raw_notes, bpm, "ByteDance Piano AI (F1 96.8%)"
        except Exception as exc:
            print(f"[경고] ByteDance Piano AI 실패, 다음 엔진으로 폴백: {exc}")

    if HAS_BASIC_PITCH:
        try:
            raw_notes = transcribe_with_basic_pitch(audio_path)
            # BPM만 librosa로 보조 추정
            bpm = 100.0
            if HAS_LIBROSA:
                try:
                    import librosa

                    y, sr = decode_audio_to_mono_pcm(audio_path, target_sr=22050, max_sec=min(max_duration, 90))
                    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
                    t_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
                    if len(t_arr):
                        bpm = float(t_arr[0])
                except Exception:
                    pass
            return raw_notes, bpm, "basic-pitch (Spotify AI)"
        except Exception as exc:
            print(f"[경고] basic-pitch 실패, CQT 엔진으로 폴백: {exc}")

    y, sr = decode_audio_to_mono_pcm(audio_path, target_sr=22050, max_sec=max_duration)
    raw_notes, bpm = transcribe_with_cqt(y, sr)
    engine = "librosa CQT 다성음 분석" if HAS_LIBROSA else "numpy 다성음 분석"
    return raw_notes, bpm, engine


# ---------------------------------------------------------------------------
# API 엔드포인트
# ---------------------------------------------------------------------------
@app.get("/")
def serve_app():
    if HTML_FILE.exists():
        return FileResponse(str(HTML_FILE), media_type="text/html; charset=utf-8")
    if LEGACY_HTML_FILE.exists():
        return FileResponse(str(LEGACY_HTML_FILE), media_type="text/html; charset=utf-8")
    return JSONResponse({"message": "TubePiano AI Server running. Place index.html beside server.py."})


@app.get("/songs.json")
def serve_songs_catalog():
    if CATALOG_FILE.exists():
        return FileResponse(str(CATALOG_FILE), media_type="application/json; charset=utf-8")
    return JSONResponse({"version": 1, "songs": []})


@app.get("/api/health")
def health_check():
    return {
        "ok": True,
        "engine": get_active_engine_name(),
        "capabilities": {
            "youtube": HAS_YT_DLP and (HAS_FFMPEG or HAS_AV),
            "basic_pitch": HAS_BASIC_PITCH,
            "librosa": HAS_LIBROSA,
            "numpy": HAS_NUMPY,
            "yt_dlp": HAS_YT_DLP,
            "ffmpeg": HAS_FFMPEG,
            "pyav": HAS_AV,
        },
    }


@app.post("/api/transcribe-youtube")
def api_transcribe_youtube(req: YouTubeTranscribeRequest):
    url = (req.url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="유튜브 URL을 입력해 주세요.")

    yt_id = extract_youtube_id(url)
    if not yt_id:
        raise HTTPException(status_code=400, detail="올바른 유튜브 영상 주소(URL)가 아닙니다.")

    with tempfile.TemporaryDirectory(prefix="tubepiano_") as tmp_dir:
        audio_path, meta = download_youtube_audio(url, tmp_dir)
        raw_notes, bpm, engine = run_transcription_pipeline(audio_path, max_duration=req.max_duration)

    final_title = (req.title or "").strip() or meta["title"] or f"유튜브 피아노 ({yt_id})"
    song = build_tubepiano_song_from_raw_notes(
        raw_notes,
        title=final_title,
        difficulty=req.difficulty,
        bpm=bpm,
        youtube_url=url,
        youtube_id=meta["youtubeId"] or yt_id,
        source="youtube-ai",
        engine=engine,
    )
    return {"ok": True, "song": song, "noteCount": len(song["notes"]), "engine": engine}


@app.post("/api/transcribe-audio")
async def api_transcribe_audio(
    file: UploadFile = File(...),
    title: str = Form(""),
    difficulty: str = Form("보통"),
    youtube_url: str = Form(""),
):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.TemporaryDirectory(prefix="tubepiano_audio_") as tmp_dir:
        saved_path = os.path.join(tmp_dir, f"upload{suffix}")
        content = await file.read()
        with open(saved_path, "wb") as f:
            f.write(content)

        raw_notes, bpm, engine = run_transcription_pipeline(saved_path, max_duration=240)

    clean_name = Path(file.filename or "오디오 악보").stem
    yt_id = extract_youtube_id(youtube_url) if youtube_url else ""
    song = build_tubepiano_song_from_raw_notes(
        raw_notes,
        title=title.strip() or clean_name,
        difficulty=difficulty,
        bpm=bpm,
        youtube_url=youtube_url.strip(),
        youtube_id=yt_id or "",
        source="audio-ai",
        engine=engine,
    )
    return {"ok": True, "song": song, "noteCount": len(song["notes"]), "engine": engine}


def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    local_ip = _get_local_ip()
    print("=" * 64)
    print("🎹 TubePiano AI 피아노 채보 서버 시작!")
    print(f"   • 현재 엔진   : {get_active_engine_name()}")
    print(f"   • yt-dlp      : {'사용 가능' if HAS_YT_DLP else '미설치 (pip install yt-dlp)'}")
    print(f"   • PC 접속     : http://localhost:{port}")
    print(f"   • 아이패드 접속: http://{local_ip}:{port} (같은 Wi-Fi)")
    print("=" * 64)
    uvicorn.run(app, host="0.0.0.0", port=port)
