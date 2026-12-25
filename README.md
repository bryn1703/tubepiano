# 🎹 TubePiano - 아이패드 피아노 연습 스튜디오

아이패드·태블릿·PC 브라우저에서 왼손/오른손 분리 연습, 따라치기, MIDI/오디오 실제 채보를 지원하는 웹 피아노 연습 앱입니다.

## 주요 기능
- **왼손 / 오른손 / 양손 분리 연습**
  - 한 손 연습 시 반대쪽 손 **자동 반주 & 반투명 노트 가이드** (`ON/OFF` 토글)
  - 손 모드별 아이패드 건반 자동 확대 (`왼손`: C3~G4 2옥타브 / `오른손`: C4~G5 2옥타브 / `양손`: C3~G5 3옥타브)
  - 손별 **따라치기 대기 모드(Wait Mode)** 및 동시 박자 반주 화음 동기화
- **실제 음악 기반 악보 추가 (서버 불필요)**
  - **MIDI (`.mid`) 파일 100% 정확한 파싱**: 템포·박자·서스테인 페달·멀티트랙 왼손/오른손 자동 분리
  - **악보 (`.json`) 불러오기 / 내보내기 (`💾`)**: PC와 아이패드 간 개별 악보 파일 공유
  - **MP3 / WAV 브라우저 직접 음정 분석**: Radix-2 FFT + 선형 배음 억제 다성음 채보
- **PC에서 가끔 유튜브 곡 추가 → 아이패드 온라인 서재 자동 반영**
  - PC에서 `add_youtube_song.py`로 유튜브 영상을 채보해 `songs.json`에 추가하고 `git push`하면, GitHub Pages 온라인 웹 앱의 아이패드 서재에 자동으로 새 악보가 추가됩니다.

---

## 파일 구성
- `index.html` — GitHub Pages 온라인 웹 앱 (단일 HTML, 서버 불필요)
- `songs.json` — 온라인 서재 외부 악보 카탈로그 (`index.html`이 시작 시 자동 동기화)
- `add_youtube_song.py` — PC에서 유튜브 URL / 오디오 파일을 채보해 `songs.json`에 자동 추가하는 CLI 도구
- `server.py` — (선택) PC에서 실시간 웹 채보 서버로 띄워 쓰고 싶을 때 실행하는 FastAPI 서버
- `requirements.txt` — PC 채보 도구용 Python 패키지 목록

---

## PC에서 새 유튜브 곡 채보해서 아이패드에 추가하기

### 1) 로컬 작업 폴더로 가져오기 & 최초 1회 패키지 설치 (PC)
```bash
git clone https://github.com/bryn1703/tubepiano.git
cd tubepiano
pip install -r requirements.txt
```
> Python 3.10~3.11 환경에서 최고 정확도의 Spotify AI 모델을 쓰려면 `pip install basic-pitch`를 추가 설치하면 자동 적용됩니다.

### 2) 새 곡 채보 & `songs.json` 자동 등록
```bash
python3 add_youtube_song.py "https://youtu.be/rA_2B7Yj4QE" --title "Flower Dance - DJ Okawari" --difficulty 보통
```
*(로컬 MP3/WAV 파일도 동일하게 넣을 수 있습니다: `python3 add_youtube_song.py "./song.mp3"`)*

### 3) GitHub에 올려 아이패드에 자동 반영
```bash
git add songs.json
git commit -m "Add new piano song"
git push
```
이제 아이패드 Safari에서 온라인 웹 앱을 새로고침하면 새 악보가 서재 맨 앞에 자동으로 추가됩니다!

---

## GitHub Pages로 무료 온라인 웹 앱 띄우기
1. 이 저장소의 **Settings → Pages** 이동
2. **Source**: `Deploy from a branch` → Branch `main` / `/ (root)` 선택 후 **Save**
3. 약 1분 뒤 생성되는 `https://<GitHub아이디>.github.io/<저장소이름>/` 주소로 아이패드 Safari 접속 → **공유 버튼 → 홈 화면에 추가**
