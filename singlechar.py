# -*- coding: utf-8 -*-
"""
動画を見ながら行う実験（単体文字の動画を使う3つの実験）

  1. 手型モデル（7クラスSVM）      : 静止指文字の動画が、正しい手型クラス（0〜6）に分類されるか
                                     モデル: fingerspelling-handshape の best_skeleton_7class_svm_model.pkl
  2. 動作モデル（Transformer vs 1D-CNN）: 動作指文字の動画が、正しい動きクラス（0〜4）に分類されるか
                                     モデル: fingerspelling-motion の transformer_<特徴量>.pt / cnn_<特徴量>.pt
  4. 単体認識（静止/動作/統一モデル）: 指文字1文字を正しく認識できるか
                                     モデル: fingerspelling-character の静止SVM・動作Transformer・統一モデル

流れ（どの実験も同じ）:
  1. 単体文字フォルダ（複数可）の動画を一覧にする
  2. 動画を選ぶ → 右手の骨格を取る（右手が1フレームも取れなければ「未検出」。自動再生しない）
  3. その実験のモデルで認識する（結果は保存して、何度見ても計算し直さない）
  4. 動画を見て正解の文字（かな）を入力する。正解は3つの実験で共通（data/single_char_labels.csv）
     手型・動きの正解クラスは、かなから自動で決める（HANDSHAPE_CLASSES・MOTION_CLASSES の対応表）。
     文字ではなくクラスで正解を入れることもできる（data/video_class_labels.csv。実験ごと）
  5. 正解と認識結果を比べて自動判定。おかしければ手で修正できる
  6. 集計して、実験記録の表に反映する

骨格は3つの実験で共通（fingerspelling-character の右手の判定で取ったもの）。
認識には各リポジトリのコードをそのまま使うので、このアプリは venv_hand など同じ Python 環境で起動する。
"""
import csv
import hashlib
import importlib
import json
import sqlite3
import sys
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from flask import Blueprint, abort, jsonify, redirect, render_template, request, send_file

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
SETTINGS_PATH = DATA_DIR / 'single_char_settings.json'
LABELS_CSV = DATA_DIR / 'single_char_labels.csv'
CLASS_LABELS_CSV = DATA_DIR / 'video_class_labels.csv'   # 文字ではなくクラスで入れた正解（実験ごと）
LANDMARK_CACHE = DATA_DIR / 'single_char_landmarks'
PLAYBACK_CACHE = DATA_DIR / 'single_char_playback'     # ブラウザで再生できない動画を H.264 に変換したもの
DB_PATH = DATA_DIR / 'experiments.db'

VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.m4v', '.mkv'}
# 動画で行う実験。title / category は実験記録の表（反映先）を探すのに使う
EXPERIMENTS = {
    'handshape': {
        'name': '1. 手型モデル（7クラスSVM）', 'short': '1. 手型モデル',
        'title': '手型モデル精度（7クラスSVM）', 'category': '1. 手型モデル',
        'kind': 'class', 'target': '手型クラスの表にある文字', 'models': ['handshape7'],
        'about': '動画の手型が、正しい手型クラス（0〜6）に分類されるかを見る。正解は文字かクラスで選ぶ',
    },
    'motion': {
        'name': '2. 動作モデル（Transformer vs 1D-CNN）', 'short': '2. 動作モデル',
        'title': '動作モデル比較（Transformer vs 1D-CNN）', 'category': '2. 動作モデル',
        'kind': 'class', 'target': '動きクラスの表にある文字', 'models': ['motion_transformer', 'motion_cnn'],
        'about': '動画の動きが、正しい動きクラス（0〜4）に分類されるかを Transformer と 1D-CNN で比べる。正解は文字かクラスで選ぶ',
    },
    'unit': {
        'name': '4. 単体認識（静止/動作/統一モデル）', 'short': '4. 単体認識',
        'title': '指文字単体認識精度（静止/動作/統一モデル）', 'category': '4. 単体認識',
        'kind': 'kana', 'target': '', 'models': ['static', 'dynamic', 'unified'],
        'about': '指文字1文字を正しく認識できるかを、静止状態モデル・動作状態モデル・統一モデルで比べる',
    },
}
EXPERIMENT_TITLE = EXPERIMENTS['unit']['title']

# モデル。type: char（fingerspelling-character）/ handshape / motion
MODEL_KINDS = [
    {'key': 'static', 'name': '静止状態モデル', 'label': '静止状態モデル（SVM）', 'setting': 'static_model', 'type': 'char', 'exp': 'unit'},
    {'key': 'dynamic', 'name': '動作状態モデル', 'label': '動作状態モデル（Transformer）', 'setting': 'dynamic_model', 'type': 'char', 'exp': 'unit'},
    {'key': 'unified', 'name': '統一モデル', 'label': '統一モデル（Transformer）', 'setting': 'unified_model', 'type': 'char', 'exp': 'unit'},
    {'key': 'handshape7', 'name': '手型7クラスSVM', 'label': '手型モデル（7クラスSVM）', 'setting': 'handshape_model', 'type': 'handshape', 'exp': 'handshape'},
    {'key': 'motion_transformer', 'name': 'Transformer', 'label': '動作モデル（Transformer）', 'setting': 'motion_transformer_model', 'type': 'motion', 'exp': 'motion'},
    {'key': 'motion_cnn', 'name': '1D-CNN', 'label': '動作モデル（1D-CNN）', 'setting': 'motion_cnn_model', 'type': 'motion', 'exp': 'motion'},
]
MODEL_BY_KEY = {m['key']: m for m in MODEL_KINDS}

# 正解のクラス分け（かな → クラス）。動画を見ながら判定するときの正解に使う
HANDSHAPE_CLASSES = {
    0: 'いきぎちぢつづへべぺや',
    1: 'あえさざただ',
    2: 'しじすずせぜふぶぷむもるれ',   # ぷ は指定に無かったので、ふ・ぶ と同じクラス2にした
    3: 'まみゆわ',
    4: 'うとどなにはばぱらりろ',
    5: 'ーおかがこごそぞぬのひびぴをん',
    6: 'くぐけげてでねほぼぽめよ',
}
KANA_BASIC = 'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん'
DAKUTEN = 'がぎぐげござじずぜぞだぢづでどばびぶべぼ'
HANDAKUTEN = 'ぱぴぷぺぽ'
MOTION_CLASSES = {
    1: 'も',
    2: DAKUTEN,
    3: 'ー' + HANDAKUTEN,
    4: 'のりん',
}
MOTION_CLASSES[0] = ''.join(k for k in KANA_BASIC if not any(k in v for v in MOTION_CLASSES.values()))
MOTION_CLASSES = dict(sorted(MOTION_CLASSES.items()))
MOTION_NAMES = {0: '静止指文字', 1: '「も」', 2: '濁点の文字', 3: '「ー」と半濁点の文字', 4: '斜めの動き：の・り・ん'}
JUDGES = ['正認識', '誤認識', '未検出', '対象外']


def models_of(exp):
    return [MODEL_BY_KEY[k] for k in EXPERIMENTS[exp]['models']]


def get_exp(name):
    if name not in EXPERIMENTS:
        abort(404)
    return name


bp = Blueprint('singlechar', __name__)
_lock = threading.Lock()      # 認識は1本ずつ（MediaPipe・モデルを同時に使わない）
_models = {}                  # 読み込んだモデル {パス: (更新時刻, pack)}
_cache = {}                   # 正解クラスの対応表など（設定を保存すると作り直す）


# ---------------------------------------------------------------- 設定
def find_character_repo():
    """
    fingerspelling-character を探す。このアプリのフォルダから上へ4階層まで、
    「<親>/fingerspelling-character」と「<親>/Fingerspelling-repos/fingerspelling-character」を順に見る
    """
    for parent in list(BASE_DIR.parents)[:4]:
        for cand in (parent / 'fingerspelling-character', parent / 'Fingerspelling-repos' / 'fingerspelling-character'):
            if (cand / 'recognize_video.py').is_file():
                return cand
    return BASE_DIR.parent / 'fingerspelling-character'


def find_dir(names, marker):
    """このアプリのフォルダから上へ4階層まで、<親>/<名前> と <親>/Fingerspelling-repos/<名前> の中から marker を含むフォルダを探す"""
    for parent in list(BASE_DIR.parents)[:4]:
        for base in (parent, parent / 'Fingerspelling-repos'):
            for name in names:
                cand = base / name
                if (cand / marker).is_file():
                    return cand
    return None


def find_file(cands):
    """候補のうち最初に見つかったファイル（無ければ最初の候補）"""
    for c in cands:
        if Path(c).is_file():
            return c
    return cands[0]


def default_settings():
    char_repo = find_character_repo()
    models = char_repo / 'results' / 'models'
    # fingerspelling-character と同じく python_画像処理/Fingerspelling/Video を使う
    video_root = char_repo.parent.parent / 'Fingerspelling' / 'Video'
    hs = (find_dir(['fingerspelling-handshape/手型モデル', '手型モデル', 'fingerspelling-handshape'],
                   'generate_skeleton_training_data.py')
          or char_repo.parent / 'fingerspelling-handshape' / '手型モデル')
    motion = (find_dir(['fingerspelling-motion', '動作モデル'], 'train_compare.py')
              or char_repo.parent / 'fingerspelling-motion')
    wd = (find_dir(['Fingerspelling-word-division', 'fingerspelling-word-division', '単語分割'], 'eval_transformer.py')
          or char_repo.parent / 'Fingerspelling-word-division')
    seg = (find_dir(['fingerspelling-segmentation'], 'segment.py')
           or char_repo.parent / 'fingerspelling-segmentation')
    seg_models = sorted((seg / 'models').glob('seg_*.pt'), key=lambda p: p.stat().st_mtime) if (seg / 'models').is_dir() else []
    return {
        'video_dir': str(video_root / '単語分割' / '単体文字'),   # 古い設定（フォルダ1つ）。video_dirs に移す
        'video_dirs': [],                 # [{"name": "山口", "path": ".../単体文字"}, ...]  複数のフォルダをまとめて扱う
        'character_repo': str(char_repo),
        'static_model': str(models / 'svm_H3+O.joblib'),
        'dynamic_model': str(models / 'dynamic_transformer_H3+O+M.pt'),
        'unified_model': str(models / 'unified_transformer_S+H3+O+M.pt'),
        'handshape_dir': str(hs),
        'handshape_model': str(hs / 'skeleton_models' / 'best_skeleton_7class_svm_model.pkl'),
        'handshape_scaler': str(hs / 'skeleton_models' / 'skeleton_svm_scaler.pkl'),
        'motion_repo': str(motion),
        'motion_transformer_model': str(motion / 'results' / 'models' / 'transformer_base+A.pt'),
        'motion_cnn_model': str(motion / 'results' / 'models' / 'cnn_base+A.pt'),
        # 3. 単語分割（wordseg.py）
        'word_dirs': [],                  # 単語動画のフォルダ [{"name", "path"}]（空なら Video/単語分割/指文字単語実験）
        'word_division_repo': str(wd),
        'word3_model': str(wd / 'best_model.pth'),
        'word2_model': str(wd / 'hand_sign_boundary_classifier.pth'),
        'word2_svm': str(find_file([wd.parent / 'hand.pickle', wd / 'hand.pickle',
                                    char_repo.parent / 'fingerspelling-svm' / 'SVM学習' / 'hand.pickle',
                                    char_repo.parent / 'fingerspelling-svm' / 'hand.pickle'])),
        # 新手法（fingerspelling-segmentation の train.py --final で保存したモデル。無ければ新しいもの）
        'seg_repo': str(seg),
        'seg_model': str(seg_models[-1] if seg_models else seg / 'models' / 'seg_conf+loc+change+skel_tcn.pt'),
        'flip': False,
        'show_result': 'after_play',     # after_play: 1回再生し終わってから結果を出す / immediately
    }


def unique_name(path, used):
    """フォルダの呼び名（動画の名前の先頭に付ける）。同じ名前があれば親フォルダの名前を前に付ける"""
    p = Path(path).expanduser()
    name = p.name or 'videos'
    if name in used:
        name = f'{p.parent.name}_{name}'
    base, i = name, 2
    while name in used:
        name = f'{base}{i}'
        i += 1
    return name.replace('/', '_')


def load_settings():
    s = default_settings()
    saved = {}
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            saved = {}
    s.update(saved)
    if not s.get('video_dirs'):
        s['video_dirs'] = [{'name': unique_name(s['video_dir'], set()), 'path': s['video_dir']}]
    if not s.get('word_dirs'):
        wdir = Path(s['video_dir']).expanduser().parent / '指文字単語実験'
        s['word_dirs'] = [{'name': unique_name(wdir, set()), 'path': str(wdir)}]
    if saved.get('key_version') != 2:
        migrate_keys(s)
    return s


def migrate_keys(s):
    """
    以前は動画を「単体文字フォルダからの相対パス」で記録していた。
    複数のフォルダを扱うため「フォルダの呼び名/相対パス」に変える（正解CSVと認識結果の両方。1回だけ行う）
    """
    prefix = s['video_dirs'][0]['name'] + '/'
    if LABELS_CSV.exists():
        with open(LABELS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        with open(LABELS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['video', 'label', 'updated_at'])
            for r in rows:
                w.writerow([prefix + r['video'], r.get('label', ''), r.get('updated_at', '')])
    if DB_PATH.exists():
        with db() as con:
            con.execute('UPDATE single_char_results SET video = ? || video', (prefix,))
    s['key_version'] = 2
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')


def save_settings(new):
    s = load_settings()
    for k in default_settings():
        if k in new:
            s[k] = new[k]
    for key in ('video_dirs', 'word_dirs'):     # 呼び名を整える（空なら自動、重複しないように）
        if key not in new:
            continue
        used, dirs = set(), []
        for d in new[key]:
            path = str(d.get('path', '')).strip()
            if not path:
                continue
            name = str(d.get('name', '')).strip().replace('/', '_') or unique_name(path, used)
            if name in used:
                name = unique_name(path, used)
            used.add(name)
            dirs.append({'name': name, 'path': path})
        s[key] = dirs
    s['key_version'] = 2
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
    _models.clear()
    _cache.clear()
    return s


DIR_SETTINGS = ['character_repo', 'handshape_dir', 'motion_repo', 'word_division_repo', 'seg_repo']
FILE_SETTINGS = ['static_model', 'dynamic_model', 'unified_model', 'handshape_model', 'handshape_scaler', 'word3_model', 'word2_model', 'word2_svm', 'seg_model',
                 'motion_transformer_model', 'motion_cnn_model']


def check_settings(s):
    """設定したパスが存在するか（画面に表示する）"""
    out = {'video_dirs': [Path(d['path']).expanduser().is_dir() for d in s['video_dirs']],
           'word_dirs': [Path(d['path']).expanduser().is_dir() for d in s['word_dirs']]}
    out['video_dir'] = any(out['video_dirs'])
    for k in DIR_SETTINGS:
        out[k] = Path(s[k]).expanduser().is_dir()
    for k in FILE_SETTINGS:
        out[k] = Path(s[k]).expanduser().is_file()
    return out


# ---------------------------------------------------------------- 動画一覧・正解CSV
def folders():
    """{呼び名: フォルダのパス}"""
    return {d['name']: Path(d['path']).expanduser() for d in load_settings()['video_dirs']}


def folder_of(video):
    return video.partition('/')[0]


def list_videos(folder=None):
    """登録したすべてのフォルダの動画。名前は「フォルダの呼び名/フォルダからの相対パス」"""
    out = []
    for name, root in folders().items():
        if folder and name != folder or not root.is_dir():
            continue
        vids = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_EXTS
                and not p.name.startswith('.')]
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


def load_labels():
    """正解CSV: video（フォルダの呼び名/フォルダからの相対パス）, label, updated_at"""
    if not LABELS_CSV.exists():
        return {}
    with open(LABELS_CSV, encoding='utf-8-sig', newline='') as f:
        return {r['video']: r['label'] for r in csv.DictReader(f) if r.get('label')}


def save_label(video, label):
    labels = load_labels()
    if label:
        labels[video] = label
    else:
        labels.pop(video, None)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec='seconds')
    old = {}
    if LABELS_CSV.exists():
        with open(LABELS_CSV, encoding='utf-8-sig', newline='') as f:
            old = {r['video']: r.get('updated_at', '') for r in csv.DictReader(f)}
    with open(LABELS_CSV, 'w', encoding='utf-8-sig', newline='') as f:   # Excel でも文字化けしないように BOM 付き
        w = csv.writer(f)
        w.writerow(['video', 'label', 'updated_at'])
        for v in sorted(labels):
            w.writerow([v, labels[v], now if v == video else old.get(v, '')])


# ---------------------------------------------------------------- DB（認識結果・手での修正）
SCHEMA = """
CREATE TABLE IF NOT EXISTS single_char_results (
    video       TEXT NOT NULL,
    model       TEXT NOT NULL,      -- static / dynamic / unified
    model_path  TEXT,
    model_mtime REAL,
    predicted   TEXT,               -- 認識した文字（未検出なら空）
    top         TEXT,               -- [[文字, 確率], ...] 上位5
    classes     TEXT,               -- そのモデルが認識できる文字の一覧
    hand_rate   REAL,               -- 右手が取れたフレームの割合
    frames      INTEGER,
    override    TEXT,               -- 手で修正した判定（空なら自動判定）
    updated_at  TEXT,
    PRIMARY KEY (video, model)
);
"""


def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def get_results(video):
    with db() as con:
        rows = con.execute('SELECT * FROM single_char_results WHERE video=?', (video,)).fetchall()
    return {r['model']: dict(r) for r in rows}


# ---------------------------------------------------------------- 各リポジトリのコードの読み込み
def char_modules():
    repo = str(Path(load_settings()['character_repo']).expanduser().resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        return {name: importlib.import_module(name)
                for name in ['extract_landmarks', 'features', 'recognize_video', 'train_static_svm']}
    except ImportError as e:
        raise RuntimeError(f'fingerspelling-character のコードを読み込めません（{repo}）: {e}')


def isolated_import(repo, names):
    """
    fingerspelling-motion などを読み込む。fingerspelling-character と同じ名前のファイル（features.py・models.py）が
    あるので、読み込む間だけ同じ名前のモジュールを外し、読み込んだ後で元に戻す
    """
    key = ('isolated', str(repo), tuple(names))
    if key in _cache:
        return _cache[key]
    repo = str(Path(repo).expanduser().resolve())
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, repo)
    try:
        mods = {n: importlib.import_module(n) for n in names}
    except ImportError as e:
        raise RuntimeError(f'{repo} のコードを読み込めません: {e}')
    finally:
        sys.path.remove(repo)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    _cache[key] = mods
    return mods


def handshape_module():
    """fingerspelling-handshape の generate_skeleton_training_data（32次元特徴量と、かな→手型クラスの対応表）"""
    return isolated_import(load_settings()['handshape_dir'], ['generate_skeleton_training_data'])['generate_skeleton_training_data']


def load_model(path, kind='char'):
    p = Path(path).expanduser()
    mtime = p.stat().st_mtime
    key = (kind, str(path))
    if key not in _models or _models[key][0] != mtime:
        if kind == 'char':
            pack = char_modules()['recognize_video'].load(p)
        elif kind == 'handshape':
            import joblib
            pack = {'svm': joblib.load(p), 'scaler': joblib.load(Path(load_settings()['handshape_scaler']).expanduser())}
            pack['classes'] = [str(int(c)) for c in pack['svm'].classes_]
        elif kind == 'motion':
            import torch
            M = isolated_import(load_settings()['motion_repo'], ['features', 'models'])
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
            net = M['models'].build_model(ckpt['model'], ckpt['in_dim'], ckpt['num_classes'])
            net.load_state_dict(ckpt['state_dict'])
            net.eval()
            pack = {'net': net, 'ckpt': ckpt, 'features_mod': M['features'],
                    'classes': [str(i) for i in range(int(ckpt['num_classes']))]}
        else:
            raise ValueError(kind)
        _models[key] = (mtime, pack)
    return _models[key][1]


def landmarks(video):
    """右手の骨格（動画の中身と左右反転の設定ごとに data/single_char_landmarks/ に保存して使い回す）"""
    s = load_settings()
    path = resolve_video(video)
    st = path.stat()
    key = hashlib.md5(f'{path}|{st.st_size}|{st.st_mtime}|{s["flip"]}'.encode()).hexdigest()
    cache = LANDMARK_CACHE / f'{key}.npz'
    if cache.exists():
        d = np.load(cache)
        return d['lm'], d['world'], int(d['width']), int(d['height']), float(d['fps'])
    lm, world, w, h, fps = char_modules()['extract_landmarks'].extract_video(path, bool(s['flip']))
    LANDMARK_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, lm=lm, world=world, width=w, height=h, fps=fps)
    return lm, world, w, h, fps


# ---------------------------------------------------------------- 認識
def char_probs(pack, blocks, valid, mods):
    """動画全体の確率（fingerspelling-character の recognize_video.py と同じ計算）"""
    F, RV = mods['features'], mods['recognize_video']
    if pack['type'] == 'svm':
        probs = RV.svm_probs(pack, blocks, valid)
        c = mods['train_static_svm'].center_frames(valid)
        return probs[c].mean(0) if len(c) else np.zeros(len(pack['classes']))
    extra = {'S': RV.svm_probs(pack['svm'], blocks, valid)} if 'svm' in pack else None
    seq = F.build(pack['features'], blocks, extra)
    if hasattr(F, 'fit_length'):
        seq = F.fit_length(seq, valid, pack.get('max_len', 0))[0]
    return RV.run_seq(pack, seq)


HANDSHAPE_SEQ = 10


def handshape_probs(pack, lm, valid):
    """
    手型7クラスSVM（fingerspelling-handshape）。学習と同じ32次元特徴量を手が取れたフレームごとに計算し、
    連続する10フレーム（320次元）ずつSVMに入れて、確率の平均を動画全体の確率とする。
    手が取れたフレームが10未満のときは、等間隔に選び直して10フレームにする
    """
    hs = handshape_module()
    feats = [hs.SkeletonFeatureExtractor.extract_features_from_frame(
        SimpleNamespace(landmark=[SimpleNamespace(x=float(a[0]), y=float(a[1]), z=float(a[2])) for a in lm[t]]))
        for t in np.flatnonzero(valid)]
    F = np.asarray(feats, dtype=np.float32)
    if len(F) < HANDSHAPE_SEQ:
        F = F[np.linspace(0, len(F) - 1, HANDSHAPE_SEQ).round().astype(int)]
    X = np.stack([F[i:i + HANDSHAPE_SEQ].reshape(-1) for i in range(len(F) - HANDSHAPE_SEQ + 1)])
    return pack['svm'].predict_proba(pack['scaler'].transform(X)).mean(0)


def motion_probs(pack, lm, w, h, fps):
    """動作モデル（fingerspelling-motion の recognize_video.py と同じ：動画全体の特徴量を標準化して1回で予測）"""
    import torch
    ckpt = pack['ckpt']
    seq = pack['features_mod'].compute_features(lm, w, h, ckpt['features'], fps)
    seq = ((seq - ckpt['mean']) / ckpt['std']).astype(np.float32)
    x = torch.from_numpy(seq[None])
    m = torch.ones(1, len(seq), dtype=torch.bool)
    with torch.no_grad():
        return torch.softmax(pack['net'](x, m), 1)[0].numpy()


def predict_all(video, exp='unit', force=False):
    """実験のモデルで認識して DB に保存。保存済みでモデルが変わっていなければ計算しない"""
    s = load_settings()
    saved = get_results(video)
    todo = []
    for m in models_of(exp):
        mp = s[m['setting']]
        if not Path(mp).expanduser().is_file():
            continue
        mtime = Path(mp).expanduser().stat().st_mtime
        old = saved.get(m['key'])
        if force or not old or old['model_path'] != mp or old['model_mtime'] != mtime:
            todo.append((m, mp, mtime))
    if not todo:
        return get_results(video)

    with _lock:
        lm, world, w, h, fps = landmarks(video)
        valid = ~np.isnan(lm).any(axis=(1, 2)) if len(lm) else np.zeros(0, bool)
        hand_rate = float(valid.mean()) if len(valid) else 0.0
        mods = blocks = None
        if valid.any() and any(m['type'] == 'char' for m, _, _ in todo):
            mods = char_modules()
            blocks = mods['features'].compute_blocks(lm, world, w, h)
        now = datetime.now().isoformat(timespec='seconds')
        with db() as con:
            for m, mp, mtime in todo:
                pack = load_model(mp, m['type'])
                classes = list(pack['classes'])
                predicted, top = '', []
                if valid.any():
                    if m['type'] == 'char':
                        probs = char_probs(pack, blocks, valid, mods)
                    elif m['type'] == 'handshape':
                        probs = handshape_probs(pack, lm, valid)
                    else:
                        probs = motion_probs(pack, lm, w, h, fps)
                    order = np.argsort(probs)[::-1][:5]
                    top = [[classes[i], round(float(probs[i]), 4)] for i in order]
                    predicted = top[0][0]
                old = saved.get(m['key']) or {}
                con.execute(
                    'INSERT OR REPLACE INTO single_char_results '
                    '(video, model, model_path, model_mtime, predicted, top, classes, hand_rate, frames, override, updated_at) '
                    'VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                    (video, m['key'], mp, mtime, predicted, json.dumps(top, ensure_ascii=False),
                     json.dumps(classes, ensure_ascii=False), hand_rate, int(len(lm)),
                     old.get('override') or '', now))
    return get_results(video)


# ---------------------------------------------------------------- 正解の文字 → 正解クラス
def cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


def model_classes(setting, kind='char'):
    """モデルが認識できる文字（読み込めなければ空）"""
    path = load_settings()[setting]
    try:
        mtime = Path(path).expanduser().stat().st_mtime
    except OSError:
        return []
    return cached(('classes', path, mtime), lambda: list(load_model(path, kind)['classes']))


def handshape_map():
    """かな → 手型クラス（HANDSHAPE_CLASSES）"""
    return {k: c for c, ks in HANDSHAPE_CLASSES.items() for k in ks}


def motion_map():
    """かな → 動きクラス（MOTION_CLASSES）"""
    return {k: c for c, ks in MOTION_CLASSES.items() for k in ks}


def class_defs(exp):
    """クラスの一覧（画面の正解の選択肢）: [{class, name, kana}]"""
    if exp == 'handshape':
        return [{'class': str(c), 'name': f'クラス{c}', 'kana': list(ks)} for c, ks in HANDSHAPE_CLASSES.items()]
    if exp == 'motion':
        return [{'class': str(c), 'name': f'クラス{c}（{MOTION_NAMES[c]}）', 'kana': list(ks)} for c, ks in MOTION_CLASSES.items()]
    return []


def class_name(model_key, cls):
    """画面に出すクラス名"""
    t = MODEL_BY_KEY[model_key]['type']
    if t == 'handshape' and str(cls).isdigit():
        return f'クラス{cls}'
    if t == 'motion' and str(cls).isdigit():
        return f'クラス{cls}（{MOTION_NAMES.get(int(cls), "")}）'
    return str(cls)


def target_of(model_key, label, result=None, cls_label=''):
    """
    正解の文字（またはクラスで入れた正解）から、そのモデルの正解（文字またはクラス番号の文字列）を求める。対象外なら None
    手型・動作はクラスで入れた正解があればそれを使い、無ければ文字からクラスを決める
    """
    t = MODEL_BY_KEY[model_key]['type']
    if t != 'char' and cls_label != '' and cls_label is not None:
        return str(cls_label)
    if not label:
        return None
    if t == 'char':
        classes = json.loads((result or {}).get('classes') or '[]')
        return label if (not classes or label in classes) else None
    mp = handshape_map() if t == 'handshape' else motion_map()
    return str(mp[label]) if label in mp else None


def load_class_labels(exp):
    """クラスで入れた正解 {動画: クラス}（実験ごと）"""
    if not CLASS_LABELS_CSV.exists():
        return {}
    with open(CLASS_LABELS_CSV, encoding='utf-8-sig', newline='') as f:
        return {r['video']: r['class'] for r in csv.DictReader(f) if r.get('exp') == exp and r.get('class', '') != ''}


def save_class_label(video, exp, cls):
    rows = []
    if CLASS_LABELS_CSV.exists():
        with open(CLASS_LABELS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = [r for r in csv.DictReader(f) if not (r['video'] == video and r.get('exp') == exp)]
    if cls != '' and cls is not None:
        rows.append({'video': video, 'exp': exp, 'class': str(cls), 'updated_at': datetime.now().isoformat(timespec='seconds')})
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASS_LABELS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['video', 'exp', 'class', 'updated_at'])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['exp'], r['video'])))


# ---------------------------------------------------------------- 判定・集計
def judge(result, label, model_key='static', cls_label=''):
    """自動判定（手での修正があればそちらを優先）。正解が未入力なら None"""
    if result is None:
        return None
    if result.get('override'):
        return result['override']
    has_gt = bool(label) or (cls_label != '' and cls_label is not None)
    tgt = target_of(model_key, label, result, cls_label)
    if has_gt and tgt is None:
        return '対象外'          # そのモデルで見ない文字（例: 静止SVM に動作指文字）
    if not result.get('predicted'):
        return '未検出'          # 右手が1フレームも取れなかった（正解が未入力でも未検出として数える）
    if not has_gt:
        return None
    return '正認識' if result['predicted'] == tgt else '誤認識'


def auto_judge(result, label, model_key='static', cls_label=''):
    r = dict(result or {})
    r['override'] = ''
    return judge(r, label, model_key, cls_label) if result else None


def video_info(video, exp='unit', labels=None, results=None, class_labels=None):
    labels = load_labels() if labels is None else labels
    class_labels = load_class_labels(exp) if class_labels is None else class_labels
    res = get_results(video) if results is None else results
    label = labels.get(video, '')
    cls_label = class_labels.get(video, '')
    out = {'video': video, 'label': label, 'class_label': cls_label, 'models': {}, 'targets': {}}
    for m in models_of(exp):
        r = res.get(m['key'])
        tgt = target_of(m['key'], label, r, cls_label)
        out['targets'][m['key']] = {'value': tgt, 'name': class_name(m['key'], tgt) if tgt is not None else None}
        if r is None:
            out['models'][m['key']] = None
            continue
        top = json.loads(r['top'] or '[]')
        out['models'][m['key']] = {
            'predicted': r['predicted'], 'predicted_name': class_name(m['key'], r['predicted']) if r['predicted'] else '',
            'top': [[c, p, class_name(m['key'], c)] for c, p in top],
            'hand_rate': r['hand_rate'], 'frames': r['frames'],
            'override': r['override'] or '', 'judge': judge(r, label, m['key'], cls_label),
            'auto': auto_judge(r, label, m['key'], cls_label),
            'updated_at': r['updated_at'],
        }
    got = [res[m['key']] for m in models_of(exp) if m['key'] in res]
    out['undetected'] = bool(got) and all(not r['predicted'] for r in got)
    out['applicable'] = (not label and not cls_label) or any(t['value'] is not None for t in out['targets'].values())
    return out


def all_results():
    with db() as con:
        rows = con.execute('SELECT * FROM single_char_results').fetchall()
    by_video = {}
    for r in rows:
        by_video.setdefault(r['video'], {})[r['model']] = dict(r)
    return by_video


def summary(folder=None, exp='unit'):
    """モデルごとの集計。folder を指定するとそのフォルダだけ、省略すると登録したすべてのフォルダ"""
    from sklearn.metrics import precision_recall_fscore_support
    labels = load_labels()
    class_labels = load_class_labels(exp)
    res = all_results()
    videos = set(list_videos(folder))
    out = []
    for m in models_of(exp):
        t = {j: 0 for j in JUDGES} | {'未判定': 0}
        conf, per_class, y_true, y_pred = {}, {}, [], []
        per_kana, per_class_kana = {}, {}          # 文字ごと（均等化に使う）
        for v in videos:
            r = res.get(v, {}).get(m['key'])
            if r is None:
                continue
            label = labels.get(v, '')
            cl = class_labels.get(v, '')
            j = judge(r, label, m['key'], cl)
            t[j or '未判定'] += 1
            tgt = target_of(m['key'], label, r, cl)
            if j in ('正認識', '誤認識', '未検出') and tgt is not None:
                pc = per_class.setdefault(tgt, {'サンプル数': 0, '正認識': 0, '誤認識': 0, '未検出': 0})
                pc['サンプル数'] += 1
                pc[j] += 1
                y_true.append(tgt)
                y_pred.append(tgt if j == '正認識' else (r['predicted'] or '未検出') if j == '誤認識' else '未検出')
                g = group_key(label, cl)
                for d in (per_kana.setdefault(g, {'n': 0, 'ok': 0}),
                          per_class_kana.setdefault(tgt, {}).setdefault(g, {'n': 0, 'ok': 0})):
                    d['n'] += 1
                    d['ok'] += j == '正認識'
            if j == '誤認識':
                key = f"{class_name(m['key'], tgt) if tgt is not None else label}→{class_name(m['key'], r['predicted'])}"
                conf[key] = conf.get(key, 0) + 1
        n = t['正認識'] + t['誤認識'] + t['未検出']
        item = {'key': m['key'], 'name': m['name'], 'label': m['label'], **t, 'サンプル数': n,
                'rate': round(100 * t['正認識'] / n, 1) if n else None,
                'confusions': sorted(conf.items(), key=lambda x: -x[1])[:10],
                'per_class': [{'class': c, 'name': class_name(m['key'], c), **per_class[c],
                               'rate': round(100 * per_class[c]['正認識'] / per_class[c]['サンプル数'], 1),
                               'balanced': balanced(per_class_kana.get(c, {}))}
                              for c in sorted(per_class, key=lambda c: (len(c), c))],
                'balanced': balanced(per_kana),
                'per_kana': {k: per_kana[k] for k in sorted(per_kana, key=kana_order)}}
        if y_true:                                # 適合率・再現率・F1（クラスの平均。未検出は外れとして数える）
            cls = sorted(set(y_true), key=lambda c: (len(c), c))
            p, rc, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=cls, average='macro', zero_division=0)
            item.update({'precision': round(100 * p, 1), 'recall': round(100 * rc, 1), 'f1': round(100 * f, 1)})
        out.append(item)
    return out


def group_key(label, cls_label):
    """均等化の単位（文字）。文字が無くクラスだけで入れた正解は「クラスN」をひとまとまりにする"""
    if label:
        return label
    return f'クラス{cls_label}' if cls_label not in ('', None) else None


KANA_ORDER = KANA_BASIC + DAKUTEN + HANDAKUTEN + 'ー'


def kana_order(k):
    return (KANA_ORDER.index(k) if k in KANA_ORDER else len(KANA_ORDER), k)


def balanced(groups):
    """
    文字ごとの本数を、いちばん少ない文字に合わせた（各文字 n_min 本ずつ）ときの認識率。
    どの n_min 本を選ぶかで結果が変わるので、すべての選び方の平均（期待値）を出す。
    これは「文字ごとの認識率の平均」と同じ値になる
    """
    gs = {k: v for k, v in groups.items() if v['n']}
    if not gs:
        return None
    n_min = min(v['n'] for v in gs.values())
    rate = sum(v['ok'] / v['n'] for v in gs.values()) / len(gs)
    return {'rate': round(100 * rate, 1), 'n_min': n_min, 'kinds': len(gs), 'samples': n_min * len(gs),
            'correct': round(rate * n_min * len(gs), 1),
            'min_kana': [k for k, v in sorted(gs.items(), key=lambda x: kana_order(x[0])) if v['n'] == n_min]}


def distribution(folder=None, exp='unit'):
    """正解データの内訳（文字ごとの本数。手型・動作はクラスごとも）"""
    labels = load_labels()
    class_labels = load_class_labels(exp)
    videos = list_videos(folder)
    kana, unlabeled = {}, 0
    for v in videos:
        g = group_key(labels.get(v, ''), class_labels.get(v, ''))
        if g is None:
            unlabeled += 1
        else:
            kana[g] = kana.get(g, 0) + 1
    out = {'videos': len(videos), 'labeled': len(videos) - unlabeled, 'unlabeled': unlabeled,
           'kana': [{'kana': k, 'n': kana[k]} for k in sorted(kana, key=kana_order)]}
    if kana:
        n_min = min(kana.values())
        out.update({'min': n_min, 'max': max(kana.values()),
                    'min_kana': [k for k in sorted(kana, key=kana_order) if kana[k] == n_min]})
    if EXPERIMENTS[exp]['kind'] == 'class':
        mk = models_of(exp)[0]['key']
        classes = {}
        for v in videos:
            label, cl = labels.get(v, ''), class_labels.get(v, '')
            tgt = target_of(mk, label, None, cl)
            if tgt is None:
                continue
            c = classes.setdefault(tgt, {'class': tgt, 'name': class_name(mk, tgt), 'n': 0, 'kana': {}})
            c['n'] += 1
            g = group_key(label, cl)
            c['kana'][g] = c['kana'].get(g, 0) + 1
        out['classes'] = [classes[c] for c in sorted(classes, key=lambda c: (len(c), c))]
        out['not_target'] = sum(1 for v in videos if group_key(labels.get(v, ''), class_labels.get(v, ''))
                                and target_of(mk, labels.get(v, ''), None, class_labels.get(v, '')) is None)
    return out


def folder_breakdown(exp='unit'):
    """フォルダごとの認識率（モデルごと）"""
    out = []
    for name in folders():
        s = summary(name, exp)
        out.append({'folder': name, 'videos': len(list_videos(name)),
                    'models': {r['key']: {'サンプル数': r['サンプル数'], '正認識': r['正認識'], 'rate': r['rate'],
                                          'balanced': r['balanced']['rate'] if r['balanced'] else None} for r in s}})
    return out


def write_rows(cols, rows, label, values):
    """実験の表の行 label に {列名: 値} を書く（列・行が無ければ足す）"""
    names = [c['name'] for c in cols]
    for k in values:
        if k not in names:
            cols.append({'name': k, 'count': k in ('正認識', '誤認識', '未検出')})
            names.append(k)
            for r in rows:
                r['values'].append('')
    row = next((r for r in rows if r['label'] == label), None)
    if row is None:
        row = {'label': label, 'values': [''] * len(cols)}
        rows.append(row)
    while len(row['values']) < len(cols):
        row['values'].append('')
    for k, v in values.items():
        row['values'][names.index(k)] = '' if v is None else str(v)


def reflect_to_experiment(exp='unit'):
    """
    集計（登録したすべてのフォルダの合計）を実験記録の表に書き込む
      1. 手型 : 行＝正解の手型クラス（クラス0〜6）。サンプル数・正認識・誤認識・未検出
      2. 動作 : 行＝モデル（Transformer / 1D-CNN）。Accuracy・Precision・Recall・F1（%）と件数
      4. 単体 : 行＝モデル（静止状態モデル / 動作状態モデル / 統一モデル）。サンプル数・正認識・誤認識・未検出
    """
    conf = EXPERIMENTS[exp]
    s = summary(None, exp)
    with db() as con:
        e = (con.execute('SELECT * FROM experiments WHERE title=?', (conf['title'],)).fetchone()
             or con.execute('SELECT * FROM experiments WHERE category=? ORDER BY id', (conf['category'],)).fetchone())
        if e is None:
            raise RuntimeError(f'実験「{conf["title"]}」が見つかりません（実験記録の画面で作ってください）')
        cols = json.loads(e['columns'])
        rows = json.loads(e['rows'])
        counts = ['サンプル数', '正認識', '誤認識', '未検出']
        bal = lambda b: b['rate'] if b else None
        if exp == 'handshape':
            for pc in s[0]['per_class']:
                write_rows(cols, rows, f"クラス{pc['class']}", {**{k: pc[k] for k in counts},
                                                               '認識率（文字均等）': bal(pc['balanced'])})
            write_rows(cols, rows, '全体', {**{k: s[0][k] for k in counts}, '認識率（文字均等）': bal(s[0]['balanced'])})
        elif exp == 'motion':
            for item in s:
                write_rows(cols, rows, item['name'], {
                    'Accuracy': item['rate'], 'Accuracy（文字均等）': bal(item['balanced']),
                    'Precision': item.get('precision'), 'Recall': item.get('recall'),
                    'F1': item.get('f1'), **{k: item[k] for k in counts}})
        else:
            for item in s:
                write_rows(cols, rows, item['name'], {**{k: item[k] for k in counts},
                                                      '認識率（文字均等）': bal(item['balanced'])})
        note = (e['notes'] or '').rstrip()
        names = list(folders())
        labels = load_labels()
        n_lab = sum(1 for v in list_videos() if labels.get(v))
        stamp = (f"[動画で集計 {datetime.now().isoformat(timespec='minutes')}] "
                 f"フォルダ {len(names)} 個（{'、'.join(names)}）, 正解入力済み {n_lab} 本"
                 + ('（Accuracy・Precision・Recall・F1 は %。Precision/Recall/F1 はクラスの平均）' if exp == 'motion' else '')
                 + ''.join(f" ／ {it['name']} 文字均等: 各文字 {it['balanced']['n_min']} 本 × {it['balanced']['kinds']} 文字"
                           for it in s if it['balanced']))
        con.execute('UPDATE experiments SET columns=?, rows=?, status=?, notes=?, updated_at=? WHERE id=?',
                    (json.dumps(cols, ensure_ascii=False), json.dumps(rows, ensure_ascii=False),
                     '実施中' if e['status'] == '予定' else e['status'],
                     (note + '\n' if note else '') + stamp,
                     datetime.now().isoformat(timespec='seconds'), e['id']))
        return e['id']


def relink_records():
    """
    動画が見つからない記録（正解CSV・認識結果）を、登録したフォルダの動画に付け直す。
    「呼び名/相対パス」の相対パスと同じ動画が、登録したフォルダのうちちょうど1つにあれば、その呼び名に直す。
    付け直し先にすでに記録がある場合と、複数のフォルダに同じ相対パスがある場合は変えない（数だけ返す）。
    """
    roots = folders()
    current = set(list_videos())

    def target(key):
        rel = key.partition('/')[2]
        cands = [f'{n}/{rel}' for n, r in roots.items() if rel and (r / rel).is_file()]
        return cands

    stats = {'labels': 0, 'results': 0, 'ambiguous': 0, 'conflict': 0, 'missing': 0}
    # 正解CSV
    if LABELS_CSV.exists():
        with open(LABELS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        keys = {r['video'] for r in rows}
        changed = False
        for r in rows:
            if r['video'] in current:
                continue
            cands = target(r['video'])
            if len(cands) != 1:
                stats['ambiguous' if cands else 'missing'] += 1
                continue
            if cands[0] in keys:
                stats['conflict'] += 1
                continue
            keys.discard(r['video'])
            keys.add(cands[0])
            r['video'] = cands[0]
            stats['labels'] += 1
            changed = True
        if changed:
            with open(LABELS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f)
                w.writerow(['video', 'label', 'updated_at'])
                for r in sorted(rows, key=lambda r: r['video']):
                    w.writerow([r['video'], r.get('label', ''), r.get('updated_at', '')])
    # クラスで入れた正解
    if CLASS_LABELS_CSV.exists():
        with open(CLASS_LABELS_CSV, encoding='utf-8-sig', newline='') as f:
            crows = list(csv.DictReader(f))
        have = {(r['video'], r['exp']) for r in crows}
        changed = False
        for r in crows:
            if r['video'] in current:
                continue
            cands = target(r['video'])
            if len(cands) == 1 and (cands[0], r['exp']) not in have:
                have.add((cands[0], r['exp']))
                r['video'] = cands[0]
                changed = True
        if changed:
            with open(CLASS_LABELS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['video', 'exp', 'class', 'updated_at'])
                w.writeheader()
                w.writerows(crows)
    # 認識結果
    with db() as con:
        videos = [r[0] for r in con.execute('SELECT DISTINCT video FROM single_char_results')]
        have = set(videos)
        for v in videos:
            if v in current:
                continue
            cands = target(v)
            if len(cands) != 1 or cands[0] in have:
                continue
            con.execute('UPDATE single_char_results SET video=? WHERE video=?', (cands[0], v))
            have.discard(v)
            have.add(cands[0])
            stats['results'] += 1
    return stats


# ---------------------------------------------------------------- 画面・API
@bp.route('/single')
def page_old():
    return redirect('/video/unit')


@bp.route('/video/<exp>')
def page(exp):
    get_exp(exp)
    return render_template('single.html')


@bp.route('/api/single/experiments')
def api_experiments():
    """画面で使う実験の設定（モデル名・クラス名など）"""
    return jsonify({k: {**v, 'key': k, 'models': [{x: m[x] for x in ('key', 'name', 'label')} for m in models_of(k)]}
                    for k, v in EXPERIMENTS.items()})


@bp.route('/api/single/settings', methods=['GET', 'PUT'])
def api_settings():
    s = save_settings(request.json or {}) if request.method == 'PUT' else load_settings()
    return jsonify({'settings': s, 'ok': check_settings(s)})


@bp.route('/api/single/videos')
def api_videos():
    exp = get_exp(request.args.get('exp', 'unit'))
    labels = load_labels()
    cls = load_class_labels(exp)
    res = all_results()
    out = []
    for v in list_videos():
        info = video_info(v, exp, labels, res.get(v, {}), cls)
        out.append({'video': v, 'folder': folder_of(v), 'label': info['label'], 'class_label': info['class_label'],
                    'undetected': info['undetected'],
                    'applicable': info['applicable'],
                    'recognized': any(x is not None for x in info['models'].values()),
                    'done': {k: (x['judge'] if x else None) for k, x in info['models'].items()}})
    return jsonify(out)


@bp.route('/api/single/classes')
def api_classes():
    """正解の文字の候補（読み込めたモデルの文字の和集合。モデルが無ければ五十音）"""
    s = load_settings()
    classes, kinds = [], {}
    for m in MODEL_KINDS:
        if m['type'] != 'char':
            continue
        p = s[m['setting']]
        if Path(p).expanduser().is_file():
            try:
                for c in load_model(p)['classes']:
                    if c not in classes:
                        classes.append(c)
                    kinds.setdefault(c, []).append(m['key'])
            except Exception:
                pass
    if not classes:
        classes = list('あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわん')
    return jsonify({'classes': classes, 'kinds': kinds})


# ブラウザ（Safari・Chrome）の <video> で再生できる映像の形式
BROWSER_CODECS = {'avc1', 'h264', 'hvc1', 'hev1', 'vp09', 'vp08', 'av01'}


def video_codec(path):
    """OpenCV で読んだ映像の形式（fourcc）。例: 'avc1'（H.264）, 'FMP4'（MPEG-4 Part 2 = OpenCV の 'mp4v'）"""
    import cv2
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    return code.to_bytes(4, 'little').decode('ascii', 'replace').strip('\x00 ')


def ffmpeg_exe():
    import shutil
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def playable_video(path):
    """
    ブラウザで再生できる動画のパスを返す。
    OpenCV の VideoWriter（fourcc 'mp4v'）で書き出した動画は MPEG-4 Part 2 という形式で、ブラウザでは再生できない。
    その場合は H.264 に変換して data/single_char_playback/ に保存し、そちらを返す（元の動画は変えない。認識には元の動画を使う）
    """
    codec = video_codec(path).lower()
    if codec in BROWSER_CODECS:
        return path
    st = path.stat()
    key = hashlib.md5(f'{path}|{st.st_size}|{st.st_mtime}'.encode()).hexdigest()
    out = PLAYBACK_CACHE / f'{key}.mp4'
    if out.exists():
        return out
    exe = ffmpeg_exe()
    if exe is None:
        raise RuntimeError(f'この動画は形式（{codec}）のためブラウザで再生できません。'
                           '変換に ffmpeg を使うので、pip install imageio-ffmpeg を実行してください')
    import subprocess
    PLAYBACK_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.mp4')
    # 幅・高さを偶数にそろえる（H.264 の yuv420p は奇数の大きさを扱えない）
    cmd = [exe, '-v', 'error', '-y', '-i', str(path), '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
           '-pix_fmt', 'yuv420p', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-movflags', '+faststart', str(tmp)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'H.264 への変換に失敗しました: {res.stderr.strip()[-300:]}')
    tmp.replace(out)
    return out


@bp.route('/api/single/video')
def api_video_file():
    path = resolve_video(request.args.get('path', ''))
    try:
        return send_file(playable_video(path), mimetype='video/mp4' if path.suffix.lower() != '.mov' else None,
                         conditional=True)
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 500


def req_exp():
    d = request.get_json(silent=True) or {}
    return get_exp(request.args.get('exp') or d.get('exp') or 'unit')


@bp.route('/api/single/info')
def api_info():
    return jsonify(video_info(request.args.get('path', ''), req_exp()))


@bp.route('/api/single/recognize', methods=['POST'])
def api_recognize():
    d = request.json or {}
    exp = req_exp()
    video = d.get('video', '')
    resolve_video(video)
    try:
        predict_all(video, exp, force=bool(d.get('force')))
    except Exception as e:                       # 画面にそのまま理由を出す
        return jsonify({'error': f'{type(e).__name__}: {e}'}), 500
    return jsonify(video_info(video, exp))


@bp.route('/api/single/label', methods=['PUT'])
def api_label():
    d = request.json or {}
    resolve_video(d.get('video', ''))
    exp = req_exp()
    save_label(d['video'], d.get('label', ''))
    if EXPERIMENTS[exp]['kind'] == 'class':          # 文字で選び直したら、クラスで入れた正解は消す（文字からクラスを決める）
        save_class_label(d['video'], exp, '')
    return jsonify(video_info(d['video'], exp))


@bp.route('/api/single/class_label', methods=['PUT'])
def api_class_label():
    """文字ではなくクラスで正解を入れる（手型・動作の実験）。空にすると文字からクラスを決める"""
    d = request.json or {}
    exp = req_exp()
    resolve_video(d.get('video', ''))
    save_class_label(d['video'], exp, d.get('class', ''))
    return jsonify(video_info(d['video'], exp))


@bp.route('/api/single/classdefs')
def api_classdefs():
    return jsonify(class_defs(req_exp()))


@bp.route('/api/single/override', methods=['PUT'])
def api_override():
    """
    判定を手で修正する。単体認識のモデルで「正認識」を選んだときは、そのモデルが認識した文字を正解にする
    （正解が決まれば、ほかのモデルも自動で判定し直される。そのモデル自身は自動判定で正認識になる）。
    手型・動作のモデルはクラスしか出さないので、正解の文字は変えずに判定だけを直す
    """
    d = request.json or {}
    if d.get('judge') and d['judge'] not in JUDGES:
        abort(400)
    judge_ = d.get('judge') or ''
    if judge_ == '正認識' and MODEL_BY_KEY.get(d.get('model'), {}).get('type') == 'char':
        r = get_results(d['video']).get(d['model'])
        if r and r['predicted']:
            save_label(d['video'], r['predicted'])
            judge_ = ''                       # 正解＝認識結果になったので自動判定に任せる
    with db() as con:
        con.execute('UPDATE single_char_results SET override=? WHERE video=? AND model=?',
                    (judge_, d['video'], d['model']))
    return jsonify(video_info(d['video'], req_exp()))


@bp.route('/api/single/relink', methods=['POST'])
def api_relink():
    return jsonify(relink_records())


@bp.route('/api/single/distribution')
def api_distribution():
    return jsonify(distribution(request.args.get('folder') or None, req_exp()))


@bp.route('/api/single/summary')
def api_summary():
    exp = req_exp()
    folder = request.args.get('folder') or None
    return jsonify({'models': summary(folder, exp), 'folders': folder_breakdown(exp)})


@bp.route('/api/single/reflect', methods=['POST'])
def api_reflect():
    try:
        eid = reflect_to_experiment(req_exp())
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 400
    return jsonify({'experiment_id': eid})


@bp.route('/api/single/export.csv')
def api_export():
    """動画ごとの結果（正解・各モデルの認識結果と判定）を CSV で出す"""
    import io
    exp = req_exp()
    labels = load_labels()
    cls = load_class_labels(exp)
    res = all_results()
    buf = io.StringIO()
    w = csv.writer(buf)
    head = ['folder', 'video', 'label']
    for m in models_of(exp):
        head += [f"{m['name']}_正解", f"{m['name']}_認識", f"{m['name']}_判定", f"{m['name']}_確率"]
    w.writerow(head)
    for v in list_videos():
        info = video_info(v, exp, labels, res.get(v, {}), cls)
        row = [folder_of(v), v, info['label']]
        for m in models_of(exp):
            x = info['models'][m['key']]
            tgt = info['targets'][m['key']]['value'] or ''
            row += ([tgt, x['predicted'], x['judge'] or '', x['top'][0][1] if x['top'] else '']
                    if x else [tgt, '', '', ''])
        w.writerow(row)
    data = ('﻿' + buf.getvalue()).encode('utf-8')
    name = f'video_results_{exp}.csv'
    path = DATA_DIR / name
    path.write_bytes(data)
    return send_file(path, mimetype='text/csv', as_attachment=True, download_name=name)
