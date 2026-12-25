#!/usr/bin/env python3
"""
TubePiano PC용 원클릭 악보 추가 도구 (add_youtube_song.py)

가끔 연습하고 싶은 새 곡이 생겼을 때 PC에서 한 번만 실행하면:
1. 유튜브 영상(또는 로컬 MP3/WAV 파일)의 실제 오디오를 분석해 정확한 피아노 악보를 생성하고
2. songs.json 카탈로그에 자동 추가합니다.
3. 이후 git push만 하면 온라인 웹 앱(GitHub Pages)의 아이패드 서재에 자동 반영됩니다!

사용 예시:
    python3 add_youtube_song.py "https://youtu.be/VIDEO_ID"
    python3 add_youtube_song.py "https://youtu.be/VIDEO_ID" --title "히사이시 조 - Summer" --difficulty 보통
    python3 add_youtube_song.py "./my_piano.mp3" --title "내 녹음곡" --difficulty 쉬움
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import server

BASE_DIR = Path(__file__).resolve().parent
CATALOG_FILE = BASE_DIR / "songs.json"


def load_catalog() -> Dict[str, Any]:
    if CATALOG_FILE.exists():
        try:
            data = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("songs"), list):
                return data
            if isinstance(data, list):
                return {"version": 1, "songs": data}
        except Exception as exc:
            print(f"[경고] 기존 songs.json 읽기 실패, 새로 생성합니다: {exc}")
    return {"version": 1, "songs": []}


def save_catalog(catalog: Dict[str, Any]) -> None:
    CATALOG_FILE.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="유튜브 URL 또는 로컬 오디오 파일을 실제 피아노 악보로 채보해 songs.json에 추가합니다."
    )
    parser.add_argument("source", help="유튜브 URL (예: https://youtu.be/...) 또는 로컬 오디오 파일 경로 (.mp3/.wav)")
    parser.add_argument("--title", "-t", default="", help="악보 제목 (비워두면 유튜브 영상 제목 또는 파일명 사용)")
    parser.add_argument(
        "--difficulty",
        "-d",
        default="보통",
        choices=["쉬움", "보통", "어려움"],
        help="악보 난이도 (쉬움 / 보통 / 어려움, 기본값: 보통)",
    )
    parser.add_argument("--max-duration", type=int, default=240, help="최대 분석 길이(초, 기본 240초)")
    parser.add_argument("--export", default="", help="개별 악보 JSON 파일로도 따로 저장할 경로 (선택)")
    args = parser.parse_args()

    src = args.source.strip()
    yt_id = server.extract_youtube_id(src)

    print("🎹 TubePiano PC 채보를 시작합니다...")
    print(f"   • 사용 엔진: {server.get_active_engine_name()}")

    if yt_id:
        print(f"   • 유튜브 영상 오디오 추출 중... ({yt_id})")
        with tempfile.TemporaryDirectory(prefix="tubepiano_cli_") as tmp_dir:
            audio_path, meta = server.download_youtube_audio(src, tmp_dir)
            print(f"   • 오디오 추출 완료: {meta.get('title') or yt_id}")
            print("   • 다성음 음정·박자 분석 중...")
            raw_notes, bpm, engine = server.run_transcription_pipeline(
                audio_path, max_duration=args.max_duration
            )
        final_title = args.title.strip() or meta.get("title") or f"유튜브 피아노 ({yt_id})"
        song = server.build_tubepiano_song_from_raw_notes(
            raw_notes,
            title=final_title,
            difficulty=args.difficulty,
            bpm=bpm,
            youtube_url=src,
            youtube_id=meta.get("youtubeId") or yt_id,
            source="youtube-ai",
            engine=engine,
        )
    else:
        audio_file = Path(src).expanduser().resolve()
        if not audio_file.exists():
            print(f"[오류] 파일을 찾을 수 없고 올바른 유튜브 URL도 아닙니다: {src}", file=sys.stderr)
            return 1
        print(f"   • 로컬 오디오 파일 분석 중: {audio_file.name}")
        raw_notes, bpm, engine = server.run_transcription_pipeline(
            str(audio_file), max_duration=args.max_duration
        )
        final_title = args.title.strip() or audio_file.stem
        song = server.build_tubepiano_song_from_raw_notes(
            raw_notes,
            title=final_title,
            difficulty=args.difficulty,
            bpm=bpm,
            source="audio-ai",
            engine=engine,
        )

    catalog = load_catalog()
    songs: List[Dict[str, Any]] = catalog["songs"]

    # 같은 유튜브 영상 + 같은 난이도가 이미 있으면 교체, 아니면 맨 앞에 추가
    if song.get("youtubeId"):
        songs = [
            s
            for s in songs
            if not (s.get("youtubeId") == song["youtubeId"] and s.get("difficulty") == song["difficulty"])
        ]
    songs.insert(0, song)
    catalog["songs"] = songs
    save_catalog(catalog)

    if args.export:
        export_path = Path(args.export).expanduser().resolve()
        export_path.write_text(json.dumps(song, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"   • 개별 JSON 저장 완료: {export_path}")

    rh_count = sum(1 for n in song["notes"] if n["hand"] == "RH")
    lh_count = sum(1 for n in song["notes"] if n["hand"] == "LH")
    print("")
    print("✅ 채보 및 songs.json 등록 완료!")
    print(f"   • 곡 제목 : {song['title']} ({song['difficulty']})")
    print(f"   • 템포/마디: {song['bpm']} BPM / {len(song['measures'])}마디")
    print(f"   • 음표 수 : 총 {len(song['notes'])}개 (오른손 {rh_count}개 / 왼손 {lh_count}개)")
    print("")
    print("🚀 아이패드 온라인 앱에 반영하려면 아래 명령을 실행하세요:")
    print('   git add songs.json && git commit -m "Add song" && git push')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
