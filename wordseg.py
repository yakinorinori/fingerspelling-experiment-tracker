# -*- coding: utf-8 -*-
"""
3. 単語分割の評価（動画を見ながら行う）

指文字の単語動画を、3クラス（静止/動作/遷移）と2クラス（文字区間/遷移区間）の方法で文字ごとに分け、
切れ目を動画のタイムライン上に赤い線で出す。1フレームずつ確かめて、単語を1文字ずつに切り出せていれば正認識、
できていなければ誤認識とする。

分割の方法（Fingerspelling-word-division のコードとモデルをそのまま使う）
  3クラス: eval_transformer.py と best_model.pth
           1フレームごとに125次元の特徴量（手が無いフレームは0）→ 5フレームずつ TimeSeriesTransformer で
           0 静止 / 1 動作 / 2 遷移 に分類（5フレーム同じラベル）。遷移（2）以外が続く区間を1文字とする
  2クラス: Transformer_Between_main.py の TransformerGestureRecognizer と TransformerLetterSplitter
           1フレームごとに遷移らしさのスコア（手が無い・最初の4フレームは0）→ スコアが 0.46 未満の区間を文字とし、
           前後を2フレームずつ削って、10フレーム以上残った区間を1文字とする
           （hand_sign_boundary_classifier.pth と hand.pickle が必要。hand.pickle の場所は設定で指定する）

  新手法: fingerspelling-segmentation（train.py --final で保存した models/seg_*.pt）
           確信度・体に対する手の位置（ガウス分布）・切り替わり・骨格から、フレームごとに 遷移/静止/動作 を出す。
           表示は3クラスと同じ色（0 静止 / 1 動作 / 2 遷移）にそろえる

正解: 動画を見て単語（かな）を入れる（data/word_labels.csv）。文字数と区間の数が同じなら「正認識」と仮に判定し、
     1文字ずつに切れているかを目で確かめて、正認識／誤認識を手で決める。
"""
import csv
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Blueprint, abort, jsonify, render_template, request, send_file

import singlechar as sc

bp = Blueprint('wordseg', __name__)
WORD_LABELS_CSV = sc.DATA_DIR / 'word_labels.csv'
_lock = threading.Lock()

METHODS = [
    {'key': 'w3', 'name': '3クラス（静止/動作/遷移）', 'short': '3クラス', 'setting': 'word3_model',
     'title': '指文字単語分割（3クラス: 静止/動作/遷移）',
     'classes': {0: '静止', 1: '動作', 2: '遷移'}},
    {'key': 'w2', 'name': '2クラス（文字区間/遷移区間）', 'short': '2クラス', 'setting': 'word2_model',
     'title': '指文字単語分割（2クラス: 文字区間/遷移区間)',
     'classes': {0: '文字区間', 2: '遷移区間'}},
    {'key': 'ns', 'name': '新手法（手がかりを組み合わせて学習）', 'short': '新手法', 'setting': 'seg_model',
     'title': '指文字単語分割（新手法: 手がかりを組み合わせて学習）',
     'classes': {0: '静止', 1: '動作', 2: '遷移'}},
]
METHOD_BY_KEY = {m['key']: m for m in METHODS}
CATEGORY = '3. 単語分割'
JUDGES = ['正認識', '誤認識', '未検出']

# 2クラスの区間の取り方（Transformer_Between_main.py と同じ）
W2_THRESHOLD = 0.46
W2_MIN_LEN = 10
W2_TRIM = 2
W3_WINDOW = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS word_results (
    video       TEXT NOT NULL,
    method      TEXT NOT NULL,      -- w3 / w2
    model_path  TEXT,
    model_mtime REAL,
    frames      INTEGER,
    fps         REAL,
    labels      TEXT,               -- フレームごとのラベル（w3: 0静止 1動作 2遷移 / w2: 0文字区間 2遷移区間）
    scores      TEXT,               -- フレームごとのスコア（w3: 遷移の確率 / w2: 遷移らしさ）
    segments    TEXT,               -- 文字区間 [[開始, 終了(含まない)], ...]
    override    TEXT,               -- 手で決めた判定（空なら自動）
    updated_at  TEXT,
    PRIMARY KEY (video, method)
);
"""


def db():
    con = sc.db()
    con.executescript(SCHEMA)
    return con


# ---------------------------------------------------------------- 動画一覧（単語動画のフォルダ）
def folders():
    return {d['name']: Path(d['path']).expanduser() for d in sc.load_settings()['word_dirs']}


def list_videos(folder=None):
    out = []
    for name, root in folders().items():
        if folder and name != folder or not root.is_dir():
            continue
        vids = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in sc.VIDEO_EXTS
                and not p.name.startswith('.') and not p.stem.endswith('_labeled')]
        out += [f'{name}/{p.relative_to(root)}' for p in vids]
    return sorted(out)


def resolve_video(video):
    name, _, rel = video.partition('/')
    root = folders().get(name)
    if root is None or not rel:
        abort(404)
    root = root.resolve()
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file():
        abort(404)
    return path


def load_words():
    if not WORD_LABELS_CSV.exists():
        return {}
    with open(WORD_LABELS_CSV, encoding='utf-8-sig', newline='') as f:
        return {r['video']: r['word'] for r in csv.DictReader(f) if r.get('word')}


def save_word(video, word):
    rows = []
    if WORD_LABELS_CSV.exists():
        with open(WORD_LABELS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['video'] != video]
    if word:
        rows.append({'video': video, 'word': word, 'updated_at': datetime.now().isoformat(timespec='seconds')})
    sc.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(WORD_LABELS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['video', 'word', 'updated_at'])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r['video']))


# ---------------------------------------------------------------- 分割
def work_dir_for(svm):
    """
    Transformer_Between_main.py は「作業フォルダの1つ上の hand.pickle」を読む。
    設定した hand.pickle を data/word2_work/hand.pickle に置き（リンクかコピー）、data/word2_work/run を作業フォルダにする
    """
    base = sc.DATA_DIR / 'word2_work'
    run = base / 'run'
    run.mkdir(parents=True, exist_ok=True)
    link = base / 'hand.pickle'
    try:
        ok = link.resolve() == svm.resolve() and link.exists()
    except OSError:
        ok = False
    if not ok:
        if link.exists() or link.is_symlink():
            link.unlink()
        try:
            link.symlink_to(svm.resolve())
        except OSError:
            import shutil
            shutil.copy2(svm, link)
    return run


class chdir:
    """Fingerspelling-word-division のコードは作業フォルダからの相対パス（../hand.pickle など）を使うので、その間だけ移る"""
    def __init__(self, path):
        self.path, self.old = str(path), None

    def __enter__(self):
        self.old = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *a):
        os.chdir(self.old)


def runs_to_segments(is_letter):
    """True が続く区間 [[開始, 終了(含まない)], ...]"""
    segs, start = [], None
    for i, v in enumerate(list(is_letter) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append([start, i])
            start = None
    return segs


def segment_w3(path, model_path, repo):
    """3クラス：eval_transformer.py の process_video と同じ計算（動画の書き出しは省く）"""
    import cv2
    import mediapipe as mp
    import torch
    mods = sc.isolated_import(repo, ['TransformerModel', 'eval_transformer'])
    E, T = mods['eval_transformer'], mods['TransformerModel']
    key = ('w3model', str(model_path), Path(model_path).stat().st_mtime)
    if key not in sc._cache:
        state = torch.load(model_path, map_location='cpu')
        conf = w3_config(repo, state)
        model = T.TimeSeriesTransformer(feature_size=conf['feature_size'], num_classes=conf['num_classes'],
                                        seq_length=conf['window'], nhead=conf['nhead'])
        model.load_state_dict(state)
        model.eval()
        sc._cache[key] = (model, conf)
    model, conf = sc._cache[key]
    D, window = conf['feature_size'], conf['window']

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    feats, prev = [], None
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                  min_detection_confidence=0.8, min_tracking_confidence=0.8) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                hl = res.multi_hand_landmarks[0]
                f = list(E.extract_hand_features(hl, prev))
                if len(f) != D:
                    raise RuntimeError(f'3クラスのモデルは {D} 次元ですが、eval_transformer.py の特徴量は {len(f)} 次元です。'
                                       'モデルを学習したときの eval_transformer.py（特徴量の関数）を使ってください')
                feats.append(f)
                prev = hl
            else:
                feats.append([0] * D)
    cap.release()
    n = len(feats)
    labels, scores = [], []
    with torch.no_grad():
        for i in range(0, n - window + 1, window):
            x = torch.tensor(feats[i:i + window], dtype=torch.float).unsqueeze(0)
            p = torch.softmax(model(x), dim=1).numpy()[0]
            labels += [int(p.argmax())] * window
            scores += [float(p[2])] * window
    if labels and len(labels) < n:                       # 端数は最後のラベルで埋める（元のコードと同じ）
        labels += [labels[-1]] * (n - len(labels))
        scores += [scores[-1]] * (n - len(scores))
    if not labels:
        labels, scores = [2] * n, [0.0] * n
    return {'frames': n, 'fps': float(fps), 'labels': labels, 'scores': scores,
            'segments': runs_to_segments([l != 2 for l in labels])}


def w3_config(repo, state):
    """
    3クラスのモデルの設定。特徴量の次元とクラス数は保存したモデルの形から、ヘッド数と窓の大きさは
    手元の eval_transformer.py の main() の値から決める（GitHub の版は 125 次元・ヘッド5・窓5）
    """
    D = int(state['decoder.weight'].shape[1])
    conf = {'feature_size': D, 'num_classes': int(state['decoder.weight'].shape[0]), 'nhead': None, 'window': W3_WINDOW}
    try:
        src = (Path(repo) / 'eval_transformer.py').read_text(encoding='utf-8')
        main = src[src.find('def main'):]
        for k, pat in [('nhead', r'nhead\s*=\s*(\d+)'), ('window', r'\bwindow\s*=\s*(\d+)')]:
            m = re.search(pat, main)
            if m:
                conf[k] = int(m.group(1))
    except OSError:
        pass
    if not conf['nhead'] or D % conf['nhead']:
        # ヘッド数がわからない・割り切れないときは、学習時と同じ（TransformerModel.py の既定の考え方）で D を割り切る最大の 9 以下
        conf['nhead'] = max(h for h in range(1, 10) if D % h == 0)
    return conf


def segment_w2(path, model_path, repo):
    """2クラス：Transformer_Between_main.py の TransformerLetterSplitter.extract_letter_frames と同じ計算"""
    import cv2
    svm = Path(sc.load_settings()['word2_svm']).expanduser()
    if not svm.is_file():
        raise RuntimeError(f'2クラスに使う hand.pickle が見つかりません: {svm}（⚙設定で場所を指定してください）')
    with chdir(work_dir_for(svm)):
        B = sc.isolated_import(repo, ['Transformer_Between_main'])['Transformer_Between_main']
        key = ('w2rec', str(model_path), Path(model_path).stat().st_mtime)
        if key not in sc._cache:
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rec = B.TransformerGestureRecognizer(model_path=str(model_path))
            out = buf.getvalue()
            if 'エラー' in out:                          # 元のコードは読み込みに失敗しても続けるので、ここで止める
                why = ('モデルの形が Transformer_Between_main.py の HandSignTransformer と合いません'
                       if 'state_dict' in out else out.strip().splitlines()[-1][:200])
                raise RuntimeError(f'2クラスのモデルを読み込めません（{Path(model_path).name}）: {why}')
            sc._cache[key] = rec
        rec = sc._cache[key]
        rec.feature_buffer, rec.prev_landmarks = [], None
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        scores = []
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):     # 元のコードはフレームごとに特徴量を print するので抑える
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                prob, _ = rec.recognize_gesture(frame)
                scores.append(float(prob) if prob is not None else 0.0)
        cap.release()
    n = len(scores)
    letter = [s < W2_THRESHOLD for s in scores]
    segs = []
    for a, b in runs_to_segments(letter):
        a2, b2 = a + W2_TRIM, b - W2_TRIM                 # 区間前後の余白を除く
        if b2 > a2 and b2 - a2 >= W2_MIN_LEN:
            segs.append([a2, b2])
    labels = [2] * n
    for a, b in segs:
        labels[a:b] = [0] * (b - a)
    return {'frames': n, 'fps': float(fps), 'labels': labels, 'scores': scores, 'segments': segs}


NS_TO_W3 = {0: 2, 1: 0, 2: 1}       # fingerspelling-segmentation（0 遷移 / 1 静止 / 2 動作）→ 表示（0 静止 / 1 動作 / 2 遷移）


def seg_api(repo):
    """fingerspelling-segmentation の fsseg.api（パッケージなので名前はぶつからない）"""
    import importlib
    import sys
    repo = str(Path(repo).expanduser().resolve())
    key = ('seg_api', repo)
    if key not in sc._cache:
        if not (Path(repo) / 'fsseg' / 'api.py').is_file():
            raise RuntimeError(f'fingerspelling-segmentation が見つかりません: {repo}（設定の「新手法のフォルダ」）')
        if repo not in sys.path:
            sys.path.insert(0, repo)
        sc._cache[key] = importlib.import_module('fsseg.api')
    return sc._cache[key]


def segment_ns(path, model_path, repo):
    """新手法：fingerspelling-segmentation の segment_video と同じ"""
    r = seg_api(repo).segment_video(path, model_path)
    probs = r['probs']
    return {'frames': r['frames'], 'fps': r['fps'], 'labels': [NS_TO_W3[int(l)] for l in r['labels']],
            'scores': [float(p[0]) for p in probs], 'segments': r['segments']}


def get_results(video):
    with db() as con:
        rows = con.execute('SELECT * FROM word_results WHERE video=?', (video,)).fetchall()
    return {r['method']: dict(r) for r in rows}


def run_methods(video, force=False):
    s = sc.load_settings()
    repo = Path(s['word_division_repo']).expanduser()
    saved = get_results(video)
    errors = {}
    for m in METHODS:
        mp_ = Path(s[m['setting']]).expanduser()
        if not mp_.is_file():
            errors[m['key']] = f'モデルが見つかりません: {mp_}'
            continue
        mtime = mp_.stat().st_mtime
        old = saved.get(m['key'])
        if not force and old and old['model_path'] == str(mp_) and old['model_mtime'] == mtime:
            continue
        try:
            with _lock:
                if m['key'] == 'ns':
                    r = segment_ns(resolve_video(video), mp_, s['seg_repo'])
                else:
                    r = (segment_w3 if m['key'] == 'w3' else segment_w2)(resolve_video(video), mp_, repo)
        except Exception as e:
            msg = f'{type(e).__name__}: {e}'
            if 'size mismatch' in msg:
                msg = msg.splitlines()[0] + '（' + msg.splitlines()[1].strip()[:160] + ' …）'
            errors[m['key']] = msg
            continue
        with db() as con:
            con.execute('INSERT OR REPLACE INTO word_results (video, method, model_path, model_mtime, frames, fps, '
                        'labels, scores, segments, override, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                        (video, m['key'], str(mp_), mtime, r['frames'], r['fps'], json.dumps(r['labels']),
                         json.dumps([round(x, 4) for x in r['scores']]), json.dumps(r['segments']),
                         (old or {}).get('override') or '', datetime.now().isoformat(timespec='seconds')))
    return errors


# ---------------------------------------------------------------- 判定・集計
def count_chars(word):
    return len([c for c in word if not c.isspace()])


def auto_judge(r, word):
    """文字数と区間の数が同じなら正認識（仮）。区間が1つも無ければ未検出"""
    segs = json.loads(r['segments'] or '[]')
    if not segs:
        return '未検出'
    if not word:
        return None
    return '正認識' if len(segs) == count_chars(word) else '誤認識'


def judge(r, word):
    if r is None:
        return None
    return r['override'] or auto_judge(r, word)


def video_info(video, words=None, results=None):
    words = load_words() if words is None else words
    res = get_results(video) if results is None else results
    word = words.get(video, '')
    out = {'video': video, 'word': word, 'chars': count_chars(word), 'methods': {}}
    for m in METHODS:
        r = res.get(m['key'])
        if r is None:
            out['methods'][m['key']] = None
            continue
        out['methods'][m['key']] = {
            'frames': r['frames'], 'fps': r['fps'], 'labels': json.loads(r['labels']),
            'scores': json.loads(r['scores']), 'segments': json.loads(r['segments']),
            'override': r['override'] or '', 'auto': auto_judge(r, word), 'judge': judge(r, word),
            'updated_at': r['updated_at'],
        }
    return out


def all_results():
    with db() as con:
        rows = con.execute('SELECT video, method, segments, override FROM word_results').fetchall()
    out = {}
    for r in rows:
        out.setdefault(r['video'], {})[r['method']] = dict(r)
    return out


def summary(folder=None):
    words = load_words()
    res = all_results()
    out = []
    for m in METHODS:
        t = {j: 0 for j in JUDGES} | {'未判定': 0}
        diff = {}
        for v in list_videos(folder):
            r = res.get(v, {}).get(m['key'])
            if r is None:
                continue
            j = judge(r, words.get(v, ''))
            t[j or '未判定'] += 1
            if words.get(v):
                d = len(json.loads(r['segments'] or '[]')) - count_chars(words[v])
                diff[d] = diff.get(d, 0) + 1
        n = t['正認識'] + t['誤認識'] + t['未検出']
        out.append({'key': m['key'], 'name': m['name'], 'short': m['short'], **t, 'サンプル数': n,
                    'rate': round(100 * t['正認識'] / n, 1) if n else None,
                    'diff': sorted(diff.items())})
    return out


def reflect():
    """実験記録の「指文字単語分割（3クラス）」「（2クラス）」の表に、行「単語（1文字ずつに分割）」として書く"""
    s = summary()
    done = []
    with db() as con:
        for item in s:
            if not item['サンプル数']:                    # まだ1本も判定していない方法は書かない
                continue
            m = METHOD_BY_KEY[item['key']]
            e = con.execute('SELECT * FROM experiments WHERE title=?', (m['title'],)).fetchone()
            if e is None:
                cands = con.execute('SELECT * FROM experiments WHERE category=? ORDER BY id', (CATEGORY,)).fetchall()
                e = next((x for x in cands if m['short'] in x['title']), None)
            if e is None and item['key'] == 'ns':          # 前からある記録には無いので作る
                now = datetime.now().isoformat(timespec='seconds')
                con.execute('INSERT INTO experiments (title, category, description, status, class_count, columns, rows, '
                            'notes, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)',
                            (m['title'], CATEGORY, '確信度・体に対する手の位置（ガウス分布）・切り替わり・骨格を組み合わせ、'
                             'フレームごとに 遷移/静止/動作 を出すモデル（fingerspelling-segmentation）による単語分割。',
                             '予定', 3, '[]', '[]', '', now, now))
                e = con.execute('SELECT * FROM experiments WHERE title=?', (m['title'],)).fetchone()
            if e is None:
                continue
            cols, rows = json.loads(e['columns']), json.loads(e['rows'])
            sc.write_rows(cols, rows, '単語（1文字ずつに分割）',
                          {k: item[k] for k in ['サンプル数', '正認識', '誤認識', '未検出']} | {'認識率': item['rate']})
            note = (e['notes'] or '').rstrip()
            stamp = (f"[単語動画で集計 {datetime.now().isoformat(timespec='minutes')}] "
                     f"フォルダ {len(folders())} 個（{'、'.join(folders())}）, 単語入力済み {len(load_words())} 本。"
                     "正認識＝単語を1文字ずつの区間に切り出せた動画")
            con.execute('UPDATE experiments SET columns=?, rows=?, status=?, notes=?, updated_at=? WHERE id=?',
                        (json.dumps(cols, ensure_ascii=False), json.dumps(rows, ensure_ascii=False),
                         '実施中' if e['status'] == '予定' else e['status'], (note + '\n' if note else '') + stamp,
                         datetime.now().isoformat(timespec='seconds'), e['id']))
            done.append(e['title'])
    if not done:
        raise RuntimeError('反映できる結果がないか、実験「指文字単語分割」が見つかりません')
    return done


# ---------------------------------------------------------------- 画面・API
@bp.route('/word')
def page():
    return render_template('word.html')


@bp.route('/api/word/config')
def api_config():
    s = sc.load_settings()
    return jsonify({'methods': [{k: m[k] for k in ('key', 'name', 'short', 'classes')} for m in METHODS],
                    'folders': s['word_dirs'], 'ok': sc.check_settings(s)})


@bp.route('/api/word/videos')
def api_videos():
    words, res = load_words(), all_results()
    out = []
    for v in list_videos():
        r = res.get(v, {})
        out.append({'video': v, 'folder': v.partition('/')[0], 'word': words.get(v, ''),
                    'done': {m['key']: judge(r.get(m['key']), words.get(v, '')) for m in METHODS},
                    'segs': {m['key']: len(json.loads(r[m['key']]['segments'])) if m['key'] in r else None for m in METHODS},
                    'recognized': any(m['key'] in r for m in METHODS)})
    return jsonify(out)


@bp.route('/api/word/info')
def api_info():
    return jsonify(video_info(request.args.get('path', '')))


@bp.route('/api/word/run', methods=['POST'])
def api_run():
    d = request.json or {}
    resolve_video(d.get('video', ''))
    errors = run_methods(d['video'], bool(d.get('force')))
    return jsonify(video_info(d['video']) | {'errors': errors})


@bp.route('/api/word/word', methods=['PUT'])
def api_word():
    d = request.json or {}
    resolve_video(d.get('video', ''))
    save_word(d['video'], (d.get('word') or '').strip())
    return jsonify(video_info(d['video']))


@bp.route('/api/word/override', methods=['PUT'])
def api_override():
    d = request.json or {}
    if d.get('judge') and d['judge'] not in JUDGES:
        abort(400)
    with db() as con:
        con.execute('UPDATE word_results SET override=? WHERE video=? AND method=?',
                    (d.get('judge') or '', d['video'], d['method']))
    return jsonify(video_info(d['video']))


@bp.route('/api/word/video')
def api_video():
    path = resolve_video(request.args.get('path', ''))
    try:
        return send_file(sc.playable_video(path), conditional=True,
                         mimetype='video/mp4' if path.suffix.lower() != '.mov' else None)
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 500


@bp.route('/api/word/summary')
def api_summary():
    folder = request.args.get('folder') or None
    return jsonify({'methods': summary(folder),
                    'folders': [{'folder': f, 'methods': {x['key']: {'rate': x['rate'], '正認識': x['正認識'],
                                                                     'サンプル数': x['サンプル数']} for x in summary(f)}}
                                for f in folders()]})


@bp.route('/api/word/reflect', methods=['POST'])
def api_reflect():
    try:
        return jsonify({'reflected': reflect()})
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 400


@bp.route('/api/word/export.csv')
def api_export():
    import io
    words, buf = load_words(), io.StringIO()
    w = csv.writer(buf)
    head = ['folder', 'video', 'word', '文字数']
    for m in METHODS:
        head += [f"{m['short']}_区間数", f"{m['short']}_区間（開始-終了フレーム）", f"{m['short']}_判定"]
    w.writerow(head)
    for v in list_videos():
        info = video_info(v, words)
        row = [v.partition('/')[0], v, info['word'], info['chars'] or '']
        for m in METHODS:
            x = info['methods'][m['key']]
            row += ([len(x['segments']), ' '.join(f'{a}-{b - 1}' for a, b in x['segments']), x['judge'] or '']
                    if x else ['', '', ''])
        w.writerow(row)
    path = sc.DATA_DIR / 'word_results.csv'
    path.write_bytes(('﻿' + buf.getvalue()).encode('utf-8'))
    return send_file(path, mimetype='text/csv', as_attachment=True, download_name='word_results.csv')
