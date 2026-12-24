# -*- coding: utf-8 -*-
"""
6. 文章中判別：手話の文章動画の中の指文字を見つけて1文字ずつ切り、切った動画の文字を認識する実験（動画を見ながら行う）

切る・認識するのは fingerspelling-segmentation-3class の sentence.py（別のプロセスで動かし、結果を JSON で受け取る）
  条件 s_3class    3クラスだけで切る（文章全体を3クラス＋HSMM で切る）
  条件 s_loc3class 指文字らしさ（手の位置）→3クラスで切る（動画ごとに「指文字／それ以外」の2状態HMMで部分を見つけ、
                   その中を3クラス＋HSMM で切る）
  条件 s_lh_loc3class 左手＋指文字らしさ→3クラスで切る（Pose の左手の手がかりと指文字らしさで、動画ごとに3状態
                   〔指文字／両手の手話／片手の手話・休み〕のHMMを当てはめ、指文字の部分の中を3クラス＋HSMM で切る）
  認識 統一モデル と 既存（静止状態SVM＋動作指文字。区間ごとにどちらかの文字を選べるとする）

判定
  目で見る  指文字の部分を見つけられたか / 1文字ずつ切れたか / 認識した文字が合っているか（統一・既存）
  自動      文章ごとに正解の単語（複数可。空白か「、」で区切る）を入れ、認識した並びの中に続けて読めるか
            （小さい文字は普通の文字、カタカナはひらがなとして扱う：りょこう・リョコウ → りよこう）
"""
import csv
import json
import re
import subprocess
import sys
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

from flask import Blueprint, abort, jsonify, render_template, request, send_file

import singlechar as sc

bp = Blueprint('sentence', __name__)
SETTINGS_PATH = sc.DATA_DIR / 'sentence_settings.json'
WORDS_CSV = sc.DATA_DIR / 'sentence_words.csv'
EXP_TITLE = '手話文章中の指文字単語判別'
EXP_CATEGORY = '6. 文章中判別'

CONDITIONS = {'s_3class': '3クラスだけで切る', 's_loc3class': '指文字らしさ（手の位置）→3クラスで切る',
              's_lh_loc3class': '左手＋指文字らしさ→3クラスで切る', 's_fsmodel3class': '指文字モデル→3クラスで切る'}
SHORT = {'s_3class': '3クラスだけ', 's_loc3class': '指文字らしさ→3クラス', 's_lh_loc3class': '左手＋指文字らしさ→3クラス',
         's_fsmodel3class': '指文字モデル→3クラス'}
MODELS = {'unified': '統一モデル', 'existing': '既存（静止SVM＋動作指文字）'}
# 目で見る判定（種類 → 選べる値。最初の値が「正しい」）
JUDGES = {
    'find': {'name': '指文字の部分', 'values': ['正しく見つけた', '見落とし', '普通の手話も指文字とした', 'ずれた']},
    'cut': {'name': '1文字ずつ', 'values': ['正しく切れた', '多く切れた', '切れていない', 'ずれた']},
    'rec_unified': {'name': '認識（統一モデル）', 'values': ['合っている', '一部合っている', '間違い']},
    'rec_existing': {'name': '認識（既存）', 'values': ['合っている', '一部合っている', '間違い']},
}
# 見つけた部分ごとの判定（最初の値が「正しい」）。見落としは正解の区間から自動で数える
#   正検出＝指文字（単語の文字）が全部入っている。誤検出＝1文字でも欠けている・入り切っていない／指文字が1文字もない／
#   手話が多く入りすぎて遷移の区間と分けにくい
REGION_VALUES = ['全部入っている', '文字が欠けている', '指文字がない', '手話が多すぎる']
STAGES = {'regions': '指文字の部分を見つけるだけ', 'letters': '1文字ずつに切って認識まで'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sentence_results (
    video      TEXT NOT NULL,
    condition  TEXT NOT NULL,
    model      TEXT,              -- 3クラスのモデル（条件名）
    data       TEXT,              -- sentence.py の結果（JSON）
    error      TEXT,
    updated_at TEXT,
    PRIMARY KEY (video, condition)
);
CREATE TABLE IF NOT EXISTS sentence_judgments (
    video      TEXT NOT NULL,
    condition  TEXT NOT NULL,
    kind       TEXT NOT NULL,     -- find / cut / rec_unified / rec_existing
    value      TEXT,
    updated_at TEXT,
    PRIMARY KEY (video, condition, kind)
);
CREATE TABLE IF NOT EXISTS sentence_region_judgments (
    video      TEXT NOT NULL,
    condition  TEXT NOT NULL,     -- 条件|モデル
    a          INTEGER NOT NULL,  -- 見つけた部分 [a, b) フレーム
    b          INTEGER NOT NULL,
    value      TEXT,
    updated_at TEXT,
    PRIMARY KEY (video, condition, a, b)
);
CREATE TABLE IF NOT EXISTS sentence_memos (
    video      TEXT NOT NULL,
    condition  TEXT NOT NULL,
    memo       TEXT,
    PRIMARY KEY (video, condition)
);
"""
_lock = threading.Lock()
_run_lock = threading.Lock()      # 同じ動画を同時に切らない（画面と先に処理の間）


def db():
    con = sc.db()
    con.executescript(SCHEMA)
    return con


# ---------------------------------------------------------------- 設定
def find_seg_repo():
    return (sc.find_dir(['fingerspelling-segmentation-3class'], 'sentence.py')
            or sc.find_character_repo().parent / 'fingerspelling-segmentation-3class')


def default_settings():
    video_root = sc.find_character_repo().parent.parent / 'Fingerspelling' / 'Video'
    d = video_root / '単語分割' / '手話指文字動画実験001'
    return {'dirs': [{'name': d.name, 'path': str(d)}], 'seg_repo': str(find_seg_repo()),
            'models': [], 'conditions': ['s_lh_loc3class', 's_fsmodel3class'], 'python': sys.executable,
            'stage': 'regions'}


def load_settings():
    s = default_settings()
    if SETTINGS_PATH.exists():
        try:
            s.update(json.loads(SETTINGS_PATH.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass
    return s


def save_settings(new):
    s = load_settings()
    for k in ('seg_repo', 'python'):
        if k in new:
            s[k] = str(new[k]).strip()
    if 'conditions' in new:
        s['conditions'] = [c for c in new['conditions'] if valid_cond(c)] or ['s_lh_loc3class']
    if 'models' in new:
        s['models'] = [str(m).strip() for m in new['models'] if str(m).strip()]
    s.pop('model', None)
    if new.get('stage') in STAGES:
        s['stage'] = new['stage']
    if 'dirs' in new:
        used, dirs = set(), []
        for d in new['dirs']:
            path = str(d.get('path', '')).strip()
            if not path:
                continue
            name = str(d.get('name', '')).strip().replace('/', '_') or sc.unique_name(path, used)
            if name in used:
                name = sc.unique_name(path, used)
            used.add(name)
            dirs.append({'name': name, 'path': path})
        s['dirs'] = dirs
    sc.DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
    return s


def check_settings(s):
    repo = Path(s['seg_repo']).expanduser()
    return {'dirs': [Path(d['path']).expanduser().is_dir() for d in s['dirs']],
            'seg_repo': (repo / 'sentence.py').is_file(), 'python': Path(s['python']).expanduser().is_file()}


# ---------------------------------------------------------------- 動画
def folders():
    return {d['name']: Path(d['path']).expanduser() for d in load_settings()['dirs']}


def list_videos(folder=None):
    out = []
    for name, root in folders().items():
        if folder and name != folder or not root.is_dir():
            continue
        vids = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in sc.VIDEO_EXTS
                and not p.name.startswith('.')]
        out += [f'{name}/{p.relative_to(root)}' for p in vids]
    return sorted(out, key=lambda v: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', v)])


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


# ---------------------------------------------------------------- 正解の単語（文章に複数）
# カタカナはひらがなと同じに扱う（ア→あ。半角カタカナも）。ー はそのまま
KATA = {c: c - 0x60 for c in range(0x30A1, 0x30F7)}
SMALL = str.maketrans('ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ', 'あいうえおつやゆよわかけアイウエオツヤユヨワカケ')


def norm(w):
    return unicodedata.normalize('NFKC', str(w or '')).translate(KATA).strip().translate(SMALL)


def split_words(text):
    return [norm(w) for w in re.split(r'[\s、，,・/／]+', unicodedata.normalize('NFC', str(text or ''))) if norm(w)]


def load_words():
    if not WORDS_CSV.exists():
        return {}
    with open(WORDS_CSV, encoding='utf-8-sig', newline='') as f:
        return {r['video']: r['words'] for r in csv.DictReader(f) if r.get('words') is not None}


def save_words(video, words):
    rows = []
    if WORDS_CSV.exists():
        with open(WORDS_CSV, encoding='utf-8-sig', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['video'] != video]
    rows.append({'video': video, 'words': words, 'updated_at': datetime.now().isoformat(timespec='seconds')})
    sc.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(WORDS_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['video', 'words', 'updated_at'])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r['video']))


def auto_judge(data, words_text):
    """
    正解の単語ごとに、認識した並びの中に続けて読めるか（sentence.py の auto_judge と同じ）。
    単語なし（空欄で保存）の文章は、指文字が無い文章として「切った本数が0なら ○」
    """
    words = split_words(words_text)
    segs = data.get('segments', [])
    rec = data.get('recognized') or {}
    out = {'words': words, 'letters': sum(len(w) for w in words), 'clips': len(segs), 'models': {}}
    cands = {}
    if 'unified' in rec:
        cands['unified'] = [{norm(x[0])} for x in rec['unified']]
    if 'static' in rec and 'dynamic' in rec:
        cands['existing'] = [{norm(s[0]), norm(d[0])} for s, d in zip(rec['static'], rec['dynamic'])]
    for m, cs in cands.items():
        used, found, pick = [False] * len(cs), [], []
        for w in words:
            pos = None
            for i in range(len(cs) - len(w) + 1):
                if not any(used[i:i + len(w)]) and all(w[j] in cs[i + j] for j in range(len(w))):
                    pos = i
                    break
            if pos is not None:
                used[pos:pos + len(w)] = [True] * len(w)
                if m == 'existing':
                    pick.append(['static' if norm(rec['static'][pos + j][0]) == w[j] else 'dynamic' for j in range(len(w))])
            found.append(pos)
            if m == 'existing' and pos is None:
                pick.append(None)
        out['models'][m] = {'found': found, 'n_found': sum(p is not None for p in found),
                            'extra': used.count(False), 'all_ok': all(p is not None for p in found) and not used.count(False),
                            **({'pick': pick} if m == 'existing' else {})}
    return out


# ---------------------------------------------------------------- 切る・認識する（sentence.py を別のプロセスで）
def stage_of(r):
    """保存した結果がどこまで済んでいるか（regions / letters）"""
    if r is None or not r['data']:
        return None
    return 'regions' if '"stage": "regions"' in r['data'] else 'letters'


def need_run(r, letters):
    """
    まだ切っていない（失敗も済みとみなす）か、1文字ずつに切る設定なのに部分を見つけただけか、
    指文字モデルの条件なのに前後に広げていた前の結果
    """
    if r is None or (letters and stage_of(r) == 'regions'):
        return True
    if str(r['condition']).startswith('s_fsmodel3class') and r['data']:
        m = re.search(r'"margin": (\d+)', r['data'])
        return bool(m and int(m.group(1)) > 0)
    return False


def load_data(r):
    """
    保存した結果。指文字モデルの条件で前後に広げていた前の結果は、作り直すまで広げる前の部分（濃いオレンジ）だけを見せる
    （1文字ずつに切った結果は広げた部分で切ってあるので見せない）
    """
    if r is None or not r['data']:
        return None
    d = json.loads(r['data'])
    if str(r['condition']).startswith('s_fsmodel3class') and d.get('margin') and d.get('regions_found') is not None:
        d.update(regions=d['regions_found'], margin=0, stage='regions', segments=[], clips=[], recognized=None, stale=True)
    return d


def run_video(video, force=False, conditions=None, models=None, letters=None):
    """letters：1文字ずつに切って認識まで（None なら ⚙設定の stage）"""
    if letters is None:
        letters = load_settings().get('stage', 'regions') == 'letters'
    path = resolve_video(video)
    s = load_settings()
    repo = Path(s['seg_repo']).expanduser()
    if not (repo / 'sentence.py').is_file():
        raise RuntimeError(f'fingerspelling-segmentation-3class が見つかりません: {repo}（⚙ 設定）')
    conds = conditions or selected_conditions()
    models = models or selected_models()
    if not models:
        raise RuntimeError('3クラスの学習済みモデルがありません（3class で python train.py）')
    cmd = [s['python'] or sys.executable, '-W', 'ignore', str(repo / 'sentence.py'), str(path), '--json',
           '--conditions', ','.join(conds), '--models', ','.join(models)]
    if force:
        cmd.append('--force')
    if not letters:
        cmd.append('--regions-only')
    with _run_lock:
        res = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
    if res.returncode != 0:
        if 'unrecognized arguments' in res.stderr:
            raise RuntimeError(f'3クラスのリポジトリ（{repo}）が古いので、そこで git pull してください（{res.stderr.strip().splitlines()[-1]}）')
        raise RuntimeError(f'sentence.py が失敗しました: {res.stderr.strip()[-800:]}')
    item = json.loads(res.stdout.strip().splitlines()[-1])[0]
    now = datetime.now().isoformat(timespec='seconds')
    with _lock, db() as con:
        for m in models:
            for c in conds:
                k = f'{c}|{m}'                                    # condition の列には「条件|モデル」を入れる
                data = item['runs'].get(k)
                con.execute('INSERT OR REPLACE INTO sentence_results VALUES (?,?,?,?,?,?)',
                            (video, k, m, json.dumps(data, ensure_ascii=False) if data else None, item['errors'].get(k), now))
    return item['errors']


_models_cache = {'key': None, 'models': [], 'fs_models': []}


def list_models(refresh=False):
    """3class の学習済みモデル [{key, title}]（sentence.py --list-models。同じ設定の間は覚えておく）"""
    s = load_settings()
    repo = Path(s['seg_repo']).expanduser()
    if not (repo / 'sentence.py').is_file():
        return []
    mdir = repo / 'models'
    ck = (str(repo), max((p.stat().st_mtime for p in list(mdir.glob('*')) + list(mdir.glob('fs/*'))), default=0) if mdir.is_dir() else 0)
    if refresh or _models_cache['key'] != ck:
        res = subprocess.run([s['python'] or sys.executable, '-W', 'ignore', str(repo / 'sentence.py'), '--list-models'],
                             cwd=str(repo), capture_output=True, text=True)
        try:
            out = json.loads(res.stdout.strip().splitlines()[-1])
            _models_cache.update(key=ck, models=out['models'], fs_models=out.get('fs_models') or [])
        except (ValueError, IndexError, KeyError):
            return []
    return _models_cache['models']


def fs_models(refresh=False):
    """学習済みの 指文字／それ以外 のモデル [{key, title}]（3class の models/fs/）"""
    list_models(refresh)
    return _models_cache['fs_models']


def valid_cond(c):
    """切り方の条件か（s_fsmodel3class@<指文字モデル> も）"""
    base, _, fs = str(c).partition('@')
    return base in CONDITIONS and (not fs or base == 's_fsmodel3class')


def cond_title(c, short=False):
    base, _, fs = str(c).partition('@')
    t = (SHORT if short else CONDITIONS).get(base, base)
    if fs:
        ft = next((x.get('title') or fs for x in fs_models() if x['key'] == fs), fs)
        t += f'［{fs}］' if short else f'［{ft}］'
    return t


def selected_models():
    """比べる3クラスのモデル（⚙設定。空なら c2_B か、学習済みの最初のもの）"""
    s = load_settings()
    if s.get('models'):
        return s['models']
    av = [m['key'] for m in list_models()]
    for c in ('c2_B', 'c5_B_C1_C2t', 'c3_B_C1_C2t'):
        if c in av:
            return [c]
    return av[:1]


def model_title(m):
    return next((x.get('title') or m for x in list_models() if x['key'] == m), m)


def run_keys():
    """比べる組み合わせ「切り方の条件|3クラスのモデル」（モデルごとに、切り方の条件を並べる）"""
    return [f'{c}|{m}' for m in selected_models() for c in selected_conditions()]


def selected_conditions():
    """使う切り方（⚙設定。既定は 左手＋指文字らしさ→3クラス だけ）"""
    cs = [c for c in load_settings().get('conditions') or [] if valid_cond(c)]
    return cs or ['s_lh_loc3class', 's_fsmodel3class']


def key_info(k):
    c, _, m = k.partition('|')
    return {'key': k, 'condition': c, 'model': m, 'cond_title': cond_title(c), 'model_title': model_title(m),
            'title': f'{cond_title(c)}（{model_title(m)}）'}


def all_results():
    with db() as con:
        rows = con.execute('SELECT * FROM sentence_results').fetchall()
        js = con.execute('SELECT * FROM sentence_judgments').fetchall()
        ms = con.execute('SELECT * FROM sentence_memos').fetchall()
    res, jud, memo = {}, {}, {}
    for r in rows:
        res.setdefault(r['video'], {})[r['condition']] = r
    for j in js:
        jud.setdefault(j['video'], {}).setdefault(j['condition'], {})[j['kind']] = j['value']
    for m in ms:
        memo.setdefault(m['video'], {})[m['condition']] = m['memo']
    return res, jud, memo


def region_judgments():
    """{動画: {条件|モデル: {'a-b': 値}}}"""
    with db() as con:
        rows = con.execute('SELECT * FROM sentence_region_judgments').fetchall()
    out = {}
    for r in rows:
        out.setdefault(r['video'], {}).setdefault(r['condition'], {})[f"{r['a']}-{r['b']}"] = r['value']
    return out


def overlaps(a, b, ivs):
    return any(min(b, int(y)) > max(a, int(x)) for x, y in ivs)


def gt_half_open(gt):
    """アノテーションの区間 [a, b]（b を含む）→ [a, b+1)"""
    return [(int(x), int(y) + 1) for x, y, *_ in gt['intervals']]


def video_find_auto(regs, gi):
    """
    動画ごとの「指文字の部分」の自動判定（1つの動画に指文字の単語が1つ）:
      正解の区間のフレームが、見つけた部分（いくつに切れていてもよい）にすべて入っている → 正しく見つけた（指文字でない部分を余分に見つけていてもよい）
      どれかの正解の区間に1フレームも重ならない → 見落とし
      それ以外（部分のつなぎ目にすき間がある・端が欠けている）→ 自動で決めない（目で見る）
    """
    if not gi:
        return None
    cov = []
    for x, y in gi:
        inside = sum(max(0, min(b, y) - max(a, x)) for a, b in merge_runs(regs))
        cov.append(inside / max(1, y - x))
    if all(c >= 1 for c in cov):
        return JUDGES['find']['values'][0]
    if any(c == 0 for c in cov):
        return JUDGES['find']['values'][1]
    return None


def merge_runs(regs):
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in regs):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def judgments_of(stored, data, gt):
    """目で見てつけた判定に、正解の区間から決まる「指文字の部分」の自動判定を足す（目で見た判定が優先）。(判定, 自動の項目)"""
    j = dict(stored)
    if 'find' not in j and data is not None and gt is not None and not gt['auto']:
        a = video_find_auto(data.get('regions', []), gt_half_open(gt))
        if a:
            j['find'] = a
            return j, ['find']
    return j, []


def region_values(regs, stored, gi):
    """
    部分ごとの判定。目で見てつけた判定があればそれ、無くて正解の区間から「全部入っている」とわかる部分は自動で 正検出：全部入っている
    （自動の判定も、ボタンを押せば目で見た判定に変えられる）。{'a-b': (値, 自動か)}
    """
    out = {}
    for a, b in regs:
        k = f'{a}-{b}'
        if stored.get(k) in REGION_VALUES:
            out[k] = (stored[k], False)
        elif gi is not None and region_auto(a, b, gi) == REGION_VALUES[0]:
            out[k] = (REGION_VALUES[0], True)
    return out


def region_auto(a, b, gi):
    """
    正解の区間からわかる判定の目安（手話が多すぎるかは目で見る）:
      重なる正解の区間が無い → 指文字がない / 重なる正解の区間がすべてこの部分に入っている → 全部入っている / それ以外 → 文字が欠けている
    """
    hit = [(x, y) for x, y in gi if min(b, y) > max(a, x)]
    if not hit:
        return '指文字がない'
    return '全部入っている' if all(a <= x and y <= b for x, y in hit) else '文字が欠けている'


def video_info(video, words=None, all_=None):
    words = load_words() if words is None else words
    res, jud, memo = all_ or all_results()
    gt = gt_for(resolve_video(video).resolve())
    rj = region_judgments()
    out = {'video': video, 'folder': video.partition('/')[0], 'words': words.get(video), 'stage_setting': load_settings().get('stage', 'regions'),
           'conditions': {}, 'keys': [key_info(k) for k in run_keys()],
           'gt': gt, 'trained': bool(gt) and is_trained(resolve_video(video).resolve(), trained_videos())}
    for c in run_keys():
        r = res.get(video, {}).get(c)
        data = load_data(r)
        js, ja = judgments_of(jud.get(video, {}).get(c, {}), data, gt)
        item = {**key_info(c), 'error': r['error'] if r is not None else None, 'data': data,
                'judgments': js, 'judge_auto': ja, 'memo': memo.get(video, {}).get(c, '')}
        if data is not None and out['words'] is not None and data.get('stage', 'letters') == 'letters':
            item['auto'] = auto_judge(data, out['words'])
        if data is not None:
            item['clips'] = [{'n': i + 1, 'seg': data['segments'][i]} for i in range(len(data.get('clips', [])))]
        if data is not None and gt is not None and not gt['auto']:
            item['det'] = detect_scores(data, gt)
        if data is not None:
            item['stage'] = data.get('stage', 'letters')
            rjv = rj.get(video, {}).get(c, {})
            gi = gt_half_open(gt) if gt and not gt['auto'] else None
            regs = data.get('regions', [])
            vals = region_values(regs, rjv, gi)
            item['regions'] = [{'a': a, 'b': b, 'value': vals.get(f'{a}-{b}', ('', False))[0],
                                'value_auto': vals.get(f'{a}-{b}', ('', False))[1],
                                'auto': None if gi is None else region_auto(a, b, gi)} for a, b in regs]
            if gi is not None:                                # 正解の区間ごとに、切った部分にすべて入ったか
                item['gt_regions'] = [{'a': x, 'b': y, 'state': '入っている' if any(a <= x and y <= b for a, b in regs)
                                       else '欠けている' if overlaps(x, y, regs) else '見落とし'} for x, y in gi]
        out['conditions'][c] = item
    return out


# ---------------------------------------------------------------- 指文字の区間の正解（文章映像のアノテーション）で自動の検証
_gt_cache = {'key': None, 'gt': {}}


def annotation_path():
    """Fingerspelling-word-division の文章のアノテーション（sentence_fs.json）"""
    s = load_settings()
    if s.get('fs_annotation') and Path(s['fs_annotation']).expanduser().is_file():
        return Path(s['fs_annotation']).expanduser()
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:5]:
        for base in (parent, parent / 'Fingerspelling-repos'):
            for name in ('Fingerspelling-word-division', 'fingerspelling-word-division'):
                c = base / name / 'skeleton' / 'annotation_output' / 'sentence_fs.json'
                if c.is_file():
                    return c
    return None


def load_gt():
    """
    {動画のフルパス: {intervals, frames, auto}}：アノテーションで完了にした映像の指文字の区間
    （音声に名前が無く自動で「指文字なし」にした映像は auto。検証には自分で付けた映像だけを使う）
    """
    ap = annotation_path()
    if ap is None:
        return {}
    st = ap.parent / 'sentence_settings.json'
    key = (str(ap), ap.stat().st_mtime, st.stat().st_mtime if st.exists() else 0)
    if _gt_cache['key'] == key:
        return _gt_cache['gt']
    dirs = {}
    if st.exists():
        try:
            dirs = {d['name']: Path(d['path']).expanduser() for d in json.loads(st.read_text(encoding='utf-8')).get('dirs', [])}
        except (OSError, ValueError):
            dirs = {}
    if not dirs:                                   # アノテーションの画面で⚙設定を保存していない＝画面の既定（sign_scene_movie）
        for parent in list(ap.parents)[:6]:
            c = next((c for c in (parent / 'Fingerspelling' / 'Video' / 'sign_scene_movie', parent / 'Video' / 'sign_scene_movie')
                      if c.is_dir()), None)
            if c is not None:
                dirs = {c.name: c}
                break
    gt = {}
    for vid, d in json.loads(ap.read_text(encoding='utf-8')).items():
        name, _, rel = vid.partition('/')
        if not d.get('done') or name not in dirs:
            continue
        p = (dirs[name] / rel)
        if p.is_file():
            gt[str(p.resolve())] = {'intervals': d['intervals'], 'frames': d.get('frames'), 'auto': d.get('auto', '')}
    _gt_cache.update(key=key, gt=gt)
    return gt


def gt_for(path, gts=None):
    """
    動画の正解の指文字区間。同じ動画をアノテーションと実験で別の場所から開いていても引けるように、
    フルパスで無ければ「フォルダ名/ファイル名」が1つだけ一致するもので引く
    """
    gts = load_gt() if gts is None else gts
    p = Path(path)
    if str(p) in gts:
        return gts[str(p)]
    tail = (p.parent.name, p.name)
    hits = [g for k, g in gts.items() if (Path(k).parent.name, Path(k).name) == tail]
    return hits[0] if len(hits) == 1 else None


def trained_videos():
    """指文字モデルの学習に使った文章映像（3class の models/fs/<条件>.json）→ 自動の検証から外す"""
    d = Path(load_settings()['seg_repo']).expanduser() / 'models' / 'fs'
    out = set()
    for p in d.glob('*.json') if d.is_dir() else []:
        try:
            out |= {str(Path(v)) for v in json.loads(p.read_text(encoding='utf-8')).get('train_videos', [])}
        except (OSError, ValueError):
            pass
    return out | {f'{Path(v).parent.name}/{Path(v).name}' for v in out}     # 別の場所から開いていても「フォルダ名/ファイル名」で引く


def is_trained(path, trained):
    p = Path(path)
    return str(p) in trained or f'{p.parent.name}/{p.name}' in trained


def _runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def detect_scores(data, gt):
    """
    見つけた指文字の部分（前後に広げる前）と正解の区間を比べる。
      frame_p / frame_r / frame_f1  フレームごと / gt_found 正解の区間のうち見つけた区間と重なった数 /
      pred_hit 見つけた区間のうち正解と重なった数
    """
    found = data.get('regions_found')
    if found is None:
        return None
    T = int(data.get('frames') or gt.get('frames') or 0)
    y = [0] * T
    for a, b in gt['intervals']:
        for t in range(max(0, a), min(T, b + 1)):
            y[t] = 1
    p = [0] * T
    for a, b in found:
        for t in range(max(0, a), min(T, b)):
            p[t] = 1
    regs = data.get('regions') or found                      # 実際に1文字ずつに切る部分（広げた後）
    gi = gt_half_open(gt)
    contained = sum(any(a <= x and y_ <= b for a, b in regs) for x, y_ in gi)
    auto = [region_auto(a, b, gi) for a, b in regs]
    tp = sum(1 for a, b in zip(y, p) if a and b)
    npred, ntrue = sum(p), sum(y)
    gr, pr = _runs(y), _runs(p)
    ov = lambda u, v: u[0] < v[1] and v[0] < u[1]
    pp, rr = tp / npred if npred else 0.0, tp / ntrue if ntrue else 0.0
    return {'tp': tp, 'n_pred': npred, 'n_true': ntrue, 'gt_regions': len(gr), 'gt_found': sum(any(ov(g, q) for q in pr) for g in gr),
            'pred_regions': len(pr), 'pred_hit': sum(any(ov(q, g) for g in gr) for q in pr),
            'frame_p': round(pp, 3), 'frame_r': round(rr, 3), 'frame_f1': round(2 * pp * rr / (pp + rr), 3) if pp + rr else 0.0,
            'gt_contained': contained, 'cut_regions': len(regs), 'cut_ok': auto.count('全部入っている'),
            'cut_missing': auto.count('文字が欠けている'), 'cut_nofs': auto.count('指文字がない')}


def det_total(rows):
    tp, npred, ntrue = sum(r['tp'] for r in rows), sum(r['n_pred'] for r in rows), sum(r['n_true'] for r in rows)
    p, r = (tp / npred if npred else 0.0), (tp / ntrue if ntrue else 0.0)
    g, gf = sum(x['gt_regions'] for x in rows), sum(x['gt_found'] for x in rows)
    q, qh = sum(x['pred_regions'] for x in rows), sum(x['pred_hit'] for x in rows)
    gc = sum(x.get('gt_contained', 0) for x in rows)
    cr, co = sum(x.get('cut_regions', 0) for x in rows), sum(x.get('cut_ok', 0) for x in rows)
    return {'videos': len(rows), 'frame_p': round(p, 3), 'frame_r': round(r, 3), 'frame_f1': round(2 * p * r / (p + r), 3) if p + r else 0.0,
            'gt_regions': g, 'gt_found': gf, 'word_recall': round(gf / g, 3) if g else None,
            'pred_regions': q, 'pred_hit': qh, 'region_precision': round(qh / q, 3) if q else None,
            'gt_contained': gc, 'contain_rate': round(gc / g, 3) if g else None,
            'cut_regions': cr, 'cut_ok': co, 'cut_ok_rate': round(co / cr, 3) if cr else None,
            'cut_missing': sum(x.get('cut_missing', 0) for x in rows), 'cut_nofs': sum(x.get('cut_nofs', 0) for x in rows)}


# ---------------------------------------------------------------- 集計・表に反映
def eval_set(folder=None):
    """
    精度を出す動画：正解の指文字の区間を付けた（自動で指文字なしではない）動画のうち、指文字モデルの学習に使っていないもの
    （手話指文字動画実験001 なら train_fs.py --show の「検証に残す」103 本）
    """
    gts, trained = load_gt(), trained_videos()
    out = {}
    for v in list_videos(folder):
        p = str(resolve_video(v).resolve())
        g = gt_for(p, gts)
        if g is not None and not g['auto'] and not is_trained(p, trained):
            out[v] = p
    return out


def summary(folder=None, eval_only=True):
    """eval_only：精度を出す動画（eval_set）だけで数える（既定）"""
    words = load_words()
    res, jud, _ = all_results()
    gts, trained = load_gt(), trained_videos()
    paths = eval_set(folder) if eval_only else {v: str(resolve_video(v).resolve()) for v in list_videos(folder)}
    rj = region_judgments()
    out = []
    for c in run_keys():
        row = {**key_info(c), 'videos': 0, 'judge': {}, 'auto': {}}
        reg = {'counts': {x: 0 for x in REGION_VALUES}, 'regions': 0, 'judged': 0, 'videos': 0, 'auto': 0}
        for v, p in paths.items():                               # 見つけた部分ごとの判定（今の部分だけ。正解から全部入っているとわかる部分は自動）
            r = res.get(v, {}).get(c)
            if r is None or not r['data']:
                continue
            if is_trained(p, trained):                           # 指文字モデルの学習に使った動画は数えない
                continue
            regs = load_data(r).get('regions', [])
            g = gt_for(p, gts)
            js = region_values(regs, rj.get(v, {}).get(c, {}), gt_half_open(g) if g is not None and not g['auto'] else None)
            reg['regions'] += len(regs)
            if js:
                reg['videos'] += 1
                reg['judged'] += len(js)
                for x, auto in js.values():
                    reg['counts'][x] += 1
                    reg['auto'] += auto
        row['region_judge'] = reg
        det_rows, n_trained = [], 0
        for v, p in paths.items():
            r, g = res.get(v, {}).get(c), gt_for(p, gts)
            if r is None or not r['data'] or g is None or g['auto']:
                continue
            if is_trained(p, trained):                           # 学習に使った映像は検証に入れない
                n_trained += 1
                continue
            sc = detect_scores(load_data(r), g)
            if sc is not None:
                det_rows.append(sc)
        row['det'] = {**det_total(det_rows), 'trained_skipped': n_trained} if det_rows else {'videos': 0, 'trained_skipped': n_trained}
        for k, j in JUDGES.items():
            row['judge'][k] = {v: 0 for v in j['values']}
        tot = {m: {'words': 0, 'found': 0, 'sent_ok': 0, 'extra': 0, 'all_ok': 0} for m in MODELS}
        n_auto = clips = letters = 0
        row['judge_auto'] = 0
        for v in paths:
            r = res.get(v, {}).get(c)
            if r is None or not r['data']:
                continue
            row['videos'] += 1
            if is_trained(paths.get(v) or resolve_video(v).resolve(), trained):   # 指文字モデルの学習に使った動画は判定を数えない
                row['trained_skipped_judge'] = row.get('trained_skipped_judge', 0) + 1
                continue
            js, ja = judgments_of(jud.get(v, {}).get(c, {}), load_data(r), gt_for(paths.get(v) or resolve_video(v).resolve(), gts))
            row['judge_auto'] += len(ja)
            for k, val in js.items():
                if k in row['judge'] and val in row['judge'][k]:
                    row['judge'][k][val] += 1
            if words.get(v) is None or load_data(r).get('stage', 'letters') == 'regions':
                continue
            a = auto_judge(load_data(r), words[v])
            n_auto += 1
            clips += a['clips']
            letters += a['letters']
            for m, x in a['models'].items():
                t = tot[m]
                t['words'] += len(a['words'])
                t['found'] += x['n_found']
                t['sent_ok'] += x['n_found'] == len(a['words'])
                t['extra'] += x['extra']
                t['all_ok'] += x['all_ok']
        row['auto'] = {'videos': n_auto, 'clips': clips, 'letters': letters,
                       **{m: {**t, 'word_rate': round(100 * t['found'] / t['words'], 1) if t['words'] else None,
                              'sent_rate': round(100 * t['sent_ok'] / n_auto, 1) if n_auto else None,
                              'all_rate': round(100 * t['all_ok'] / n_auto, 1) if n_auto else None}
                          for m, t in tot.items()}}
        out.append(row)
    return out


def reflect():
    """
    実験「手話文章中の指文字単語判別」の表に、条件ごとの行を書く
      <条件> 指文字の部分 / 1文字ずつ / 認識（統一モデル）/ 認識（既存） … 目で見た判定の件数と、正しい割合
      <条件> 自動 統一モデル / 既存 … 正解の単語の数・読めた単語の数・単語の正解率・文章の正解率・余分な区間
    """
    s = summary()
    with db() as con:
        e = (con.execute('SELECT * FROM experiments WHERE title=?', (EXP_TITLE,)).fetchone()
             or con.execute('SELECT * FROM experiments WHERE category=? ORDER BY id', (EXP_CATEGORY,)).fetchone())
        if e is None:
            raise RuntimeError(f'実験「{EXP_TITLE}」が見つかりません（実験記録の画面で作ってください）')
        cols, rows = json.loads(e['columns']), json.loads(e['rows'])
        written = 0
        for item in s:
            short = f"{item['model']} {cond_title(item['condition'], short=True)}"
            for k, j in JUDGES.items():
                cnt = item['judge'][k]
                n = sum(cnt.values())
                if not n:
                    continue
                good = cnt[j['values'][0]]
                sc.write_rows(cols, rows, f'{short} {j["name"]}',
                              {'サンプル数': n, '正認識': good, '誤認識': n - good, '認識率': round(100 * good / n, 1),
                               **{f'内訳 {v}': cnt[v] for v in j['values'][1:]}})
                written += 1
            rg = item.get('region_judge') or {}
            if rg.get('judged'):
                n, good = rg['judged'], rg['counts'][REGION_VALUES[0]]
                sc.write_rows(cols, rows, f'{short} 見つけた部分ごと',
                              {'サンプル数': n, '正認識': good, '誤認識': n - good, '認識率': round(100 * good / n, 1),
                               **{f'内訳 {x}': rg['counts'][x] for x in REGION_VALUES[1:]}, '正解から自動で正検出': rg.get('auto', 0),
                               '文章数': rg['videos']})
                written += 1
            dt = item.get('det') or {}
            if dt.get('videos'):
                sc.write_rows(cols, rows, f'{short} 自動 指文字の部分',
                              {'サンプル数': dt['gt_regions'], '正認識': dt['gt_found'], '誤認識': dt['gt_regions'] - dt['gt_found'],
                               '認識率': round(100 * dt['word_recall'], 1) if dt['word_recall'] is not None else None,
                               '区間の適合率': round(100 * dt['region_precision'], 1) if dt['region_precision'] is not None else None,
                               'フレームF1': dt['frame_f1'], '文章数': dt['videos']})
                sc.write_rows(cols, rows, f'{short} 自動 全部入って切れた部分',
                              {'サンプル数': dt['cut_regions'], '正認識': dt['cut_ok'], '誤認識': dt['cut_regions'] - dt['cut_ok'],
                               '認識率': round(100 * dt['cut_ok_rate'], 1) if dt['cut_ok_rate'] is not None else None,
                               '内訳 文字が欠けている': dt['cut_missing'], '内訳 指文字がない': dt['cut_nofs'],
                               '正解の区間が全部入った': f"{dt['gt_contained']} / {dt['gt_regions']}", '文章数': dt['videos']})
                written += 1
                written += 1
            a = item['auto']
            if not a['videos']:
                continue
            for m, name in MODELS.items():
                t = a[m]
                if not t['words']:
                    continue
                sc.write_rows(cols, rows, f'{short} 自動 {name}',
                              {'サンプル数': t['words'], '正認識': t['found'], '誤認識': t['words'] - t['found'],
                               '認識率': t['word_rate'], '文章の正解率': t['sent_rate'], '余分な区間': t['extra'],
                               '文章数': a['videos']})
                written += 1
        if not written:
            raise RuntimeError('まだ判定した動画がありません')
        note = (e['notes'] or '').rstrip()
        ev = eval_set()
        stamp = (f"[文章動画で集計 {datetime.now().isoformat(timespec='minutes')}] フォルダ {'、'.join(folders())}。"
                 f"精度は 正解の指文字の区間を付けた動画のうち指文字モデルの学習に使っていない {len(ev)} 本だけで出す"
                 "（手話指文字動画実験001 は train_fs.py --show の「検証に残す」。一覧は fingerspelling-segmentation-3class/results/fs_split.csv）。"
                 "目で見た判定は 正認識＝正しく見つけた／正しく切れた／合っている。"
                 "自動は 正解の単語ごとに認識した並びの中に続けて読めたか（既存は区間ごとに静止SVMか動作指文字のどちらかを選べる）、"
                 "文章の正解率＝その文章の単語がすべて読めた割合、余分な区間＝単語に使われなかった区間の数")
        con.execute('UPDATE experiments SET columns=?, rows=?, status=?, notes=?, updated_at=? WHERE id=?',
                    (json.dumps(cols, ensure_ascii=False), json.dumps(rows, ensure_ascii=False),
                     '実施中' if e['status'] == '予定' else e['status'],
                     '\n'.join([l for l in note.split('\n') if l and not l.startswith('[文章動画で集計')] + [stamp]),   # 前の集計の説明は置き換える
                     datetime.now().isoformat(timespec='seconds'), e['id']))
        return e['id']


# ---------------------------------------------------------------- 画面・API
@bp.route('/sentence')
def page():
    return render_template('sentence.html', conditions=CONDITIONS, models=MODELS, judges=JUDGES, region_values=REGION_VALUES)


@bp.route('/api/sentence/settings', methods=['GET', 'PUT'])
def api_settings():
    s = save_settings(request.json or {}) if request.method == 'PUT' else load_settings()
    if request.method == 'PUT':
        prefetch.poke()                                   # フォルダ・モデルが変わったら見直す
    return jsonify({'settings': s, 'ok': check_settings(s)})


@bp.route('/api/sentence/models')
def api_models():
    return jsonify(list_models())


@bp.route('/api/sentence/videos')
def api_videos():
    words = load_words()
    res, jud, _ = all_results()
    out = []
    keys = run_keys()
    gts, trained = load_gt(), trained_videos()
    for v in list_videos():
        g = gt_for(resolve_video(v).resolve(), gts)
        find = {}                                               # 「指文字の部分」（動画全体）が判定済みか（自動の判定も含む）
        for c in keys:
            r = res.get(v, {}).get(c)
            js, _ = judgments_of(jud.get(v, {}).get(c, {}), load_data(r), g)
            find[c] = 'find' in js
        out.append({'video': v, 'folder': v.partition('/')[0], 'words': words.get(v), 'find': find,
                    'trained': bool(g) and is_trained(resolve_video(v).resolve(), trained),
                    'done': {c: len(jud.get(v, {}).get(c, {})) for c in keys},
                    'run': {c: c in res.get(v, {}) for c in keys}})
    return jsonify({'videos': out, 'folders': list(folders()), 'keys': [key_info(k) for k in keys]})


@bp.route('/api/sentence/info')
def api_info():
    return jsonify(video_info(request.args.get('path', '')))


@bp.route('/api/sentence/run', methods=['POST'])
def api_run():
    d = request.json or {}
    try:
        errors = run_video(d.get('video', ''), bool(d.get('force')))
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 500
    return jsonify(video_info(d['video']) | {'errors': errors})


class Prefetch:
    """
    文章動画のフォルダの動画を、選んだモデル × 切り方の条件で、バックグラウンドで先に切り続ける。
    いま開いている動画の後ろから順に。1本ずつ _run_lock を取るので、画面で開いた動画は待っても今の1本が終わるまで。
    全部済んだら30秒ごとに、新しい動画・モデルが無いか見直す
    """
    def __init__(self):
        self.focus = None
        self.paused = False
        self.failed = set()          # 失敗した（動画, 組み合わせの並び）。同じなら繰り返さない
        self.state = {'running': False, 'done': 0, 'total': 0, 'current': '', 'errors': 0, 'last_error': '',
                      'gt_total': 0, 'gt_done': 0, 'reflected': '', 'reflect_error': ''}
        self._reflected_sig = None
        self._thread = None
        self._wake = threading.Event()

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def poke(self):
        self._wake.set()

    def _loop(self):
        import time
        while True:
            if self.paused:
                self.state['running'] = False
                self._wake.wait(5)
                self._wake.clear()
                continue
            try:
                keys = tuple(run_keys())
                vids = list_videos()
                focus = self.focus
                if focus in vids:
                    i = vids.index(focus)
                    vids = vids[i:] + vids[:i]
                gts = load_gt()
                has_gt = {v for v in vids if (g := gt_for(resolve_video(v).resolve(), gts)) is not None and not g['auto']}
                rest = [v for v in vids if v != focus]      # 開いた動画の次は、正解の区間がある動画から先に
                vids = ([focus] if focus in vids else []) + [v for v in rest if v in has_gt] + [v for v in rest if v not in has_gt]
                res, _, _ = all_results()
                letters = load_settings().get('stage', 'regions') == 'letters'
                pending = [v for v in vids if any(need_run(res.get(v, {}).get(k), letters) for k in keys)
                           and (v, keys) not in self.failed]
                self.state.update(total=len(vids), done=len(vids) - len(pending), running=bool(pending),
                                  gt_total=len(has_gt), gt_done=len([v for v in has_gt if v not in pending]))
                gt_pending = [v for v in pending if v in has_gt]
                if not gt_pending:                          # 正解の区間がある動画が全部済んだら、表に自動で反映
                    self._auto_reflect(keys, res)
                if not pending:
                    self.state['current'] = ''
                    self._wake.wait(30)
                    self._wake.clear()
                    continue
                for v in pending:
                    if self.paused or self.focus != focus or self._wake.is_set():
                        self._wake.clear()
                        break
                    self.state['current'] = v
                    try:
                        run_video(v)
                        self.state['done'] += 1
                    except Exception as e:                 # 1本の失敗で止めない
                        self.failed.add((v, keys))
                        self.state['errors'] = len(self.failed)
                        self.state['last_error'] = f'{v}: {e}'
            except Exception as e:
                self.state['last_error'] = f'{type(e).__name__}: {e}'
                time.sleep(10)


    def _auto_reflect(self, keys, res):
        """結果が変わったときだけ、実験「手話文章中の指文字単語判別」の表に書く（⚙設定 auto_reflect。既定は書く）"""
        if not load_settings().get('auto_reflect', True):
            return
        sig = (keys, sum(len(x) for x in res.values()), annotation_mtime())
        if sig == self._reflected_sig:
            return
        self._reflected_sig = sig
        try:
            reflect()
            self.state.update(reflected=datetime.now().isoformat(timespec='minutes'), reflect_error='')
        except Exception as e:
            self.state['reflect_error'] = str(e)


def annotation_mtime():
    ap = annotation_path()
    return ap.stat().st_mtime if ap else 0


prefetch = Prefetch()


@bp.route('/api/sentence/prefetch', methods=['GET', 'POST'])
def api_prefetch():
    """先に処理する状況（POST で {focus: 開いた動画, paused: true/false}）"""
    if request.method == 'POST':
        d = request.json or {}
        if 'focus' in d:
            prefetch.focus = d['focus']
        if 'paused' in d:
            prefetch.paused = bool(d['paused'])
        prefetch.poke()
    prefetch.start()
    return jsonify({**prefetch.state, 'paused': prefetch.paused})


@bp.route('/api/sentence/words', methods=['PUT'])
def api_words():
    d = request.json or {}
    resolve_video(d.get('video', ''))
    save_words(d['video'], unicodedata.normalize('NFC', str(d.get('words', ''))).strip())
    return jsonify(video_info(d['video']))


@bp.route('/api/sentence/judge', methods=['PUT'])
def api_judge():
    d = request.json or {}
    if not valid_cond(str(d.get('condition', '')).partition('|')[0]) or d.get('kind') not in JUDGES:
        abort(400)
    with db() as con:
        if d.get('value'):
            if d['value'] not in JUDGES[d['kind']]['values']:
                abort(400)
            con.execute('INSERT OR REPLACE INTO sentence_judgments VALUES (?,?,?,?,?)',
                        (d['video'], d['condition'], d['kind'], d['value'], datetime.now().isoformat(timespec='seconds')))
        else:
            con.execute('DELETE FROM sentence_judgments WHERE video=? AND condition=? AND kind=?',
                        (d['video'], d['condition'], d['kind']))
    return jsonify(video_info(d['video']))


@bp.route('/api/sentence/region_judge', methods=['PUT'])
def api_region_judge():
    """見つけた部分ごとの判定 {video, condition, a, b, value}（value が空なら消す）"""
    d = request.json or {}
    if not valid_cond(str(d.get('condition', '')).partition('|')[0]):
        abort(400)
    a, b = int(d['a']), int(d['b'])
    with db() as con:
        if d.get('value'):
            if d['value'] not in REGION_VALUES:
                abort(400)
            con.execute('INSERT OR REPLACE INTO sentence_region_judgments VALUES (?,?,?,?,?,?)',
                        (d['video'], d['condition'], a, b, d['value'], datetime.now().isoformat(timespec='seconds')))
        else:
            con.execute('DELETE FROM sentence_region_judgments WHERE video=? AND condition=? AND a=? AND b=?',
                        (d['video'], d['condition'], a, b))
    return jsonify(video_info(d['video']))


@bp.route('/api/sentence/letters', methods=['POST'])
def api_letters():
    """この動画を、見つけた部分の中で1文字ずつに切って認識する（⚙設定が「部分だけ」でも）"""
    d = request.json or {}
    try:
        errors = run_video(d.get('video', ''), letters=True)
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 500
    return jsonify({'errors': errors, 'info': video_info(d['video'])})


@bp.route('/api/sentence/memo', methods=['PUT'])
def api_memo():
    d = request.json or {}
    with db() as con:
        con.execute('INSERT OR REPLACE INTO sentence_memos VALUES (?,?,?)', (d['video'], d['condition'], d.get('memo', '')))
    return jsonify({'ok': True})


@bp.route('/api/sentence/video')
def api_video():
    path = resolve_video(request.args.get('path', ''))
    try:
        return send_file(sc.playable_video(path), conditional=True,
                         mimetype='video/mp4' if path.suffix.lower() != '.mov' else None)
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 500


@bp.route('/api/sentence/clip')
def api_clip():
    """切った動画（sentence.py が results/clips/sentence/ に書き出したもの）"""
    video, cond, n = request.args.get('path', ''), request.args.get('condition', ''), int(request.args.get('n', 0))
    res, _, _ = all_results()
    r = res.get(video, {}).get(cond)
    if r is None or not r['data']:
        abort(404)
    clips = json.loads(r['data']).get('clips', [])
    if not 1 <= n <= len(clips):
        abort(404)
    p = Path(clips[n - 1])
    root = (Path(load_settings()['seg_repo']).expanduser() / 'results').resolve()
    if root not in p.resolve().parents or not p.is_file():
        abort(404)
    return send_file(p, mimetype='video/mp4', conditional=True)


@bp.route('/api/sentence/summary')
def api_summary():
    folder = request.args.get('folder') or None
    eo = request.args.get('all') != '1'
    return jsonify({'summary': summary(folder, eo), 'judges': JUDGES, 'models': MODELS, 'eval_only': eo,
                    'eval_videos': len(eval_set(folder)), 'videos': len(list_videos(folder))})


@bp.route('/api/sentence/allmodels')
def api_allmodels():
    """⚙設定で選べる3クラスのモデルと、いま選んでいるもの"""
    return jsonify({'models': list_models(refresh=True), 'fs_models': fs_models(), 'selected': selected_models()})


FS_TRAIN_TITLE = '指文字区間の検出モデル（学習データでのスコア）'
FS_DATA_SHORT = {'自分で区間を付けた文章映像': '手で付けた文章', '自動で指文字なしの文章映像': '指文字なしの文章',
                 '指文字の単語（3クラスの正解）': '単語', '交差検証': '交差検証'}


def fs_runs():
    """3class の results/fs_*（train_fs.py の結果。新しい順）"""
    d = Path(load_settings()['seg_repo']).expanduser() / 'results'
    return sorted((p for p in d.glob('fs_*') if (p / 'summary.csv').is_file()), reverse=True) if d.is_dir() else []


def import_fs_train(run=None):
    """
    train_fs.py の summary.csv を実験「指文字区間の検出モデル（学習データでのスコア）」の表に書く（無ければ作る）
      行＝<条件> <データ>。列＝動画数・フレームの適合率／再現率／F1・区間の再現率・区間の適合率・指文字と判定したフレーム
    学習に使った動画でのスコアなので、学習が進んだかの確認用（モデルの良し悪しは 実験001 で見る）
    """
    runs = fs_runs()
    path = next((p for p in runs if p.name == run), None) if run else (runs[0] if runs else None)
    if path is None:
        raise RuntimeError('train_fs.py の結果（results/fs_*/summary.csv）が見つかりません')
    with open(path / 'summary.csv', encoding='utf-8-sig') as f:
        recs = list(csv.DictReader(f))
    if not recs:
        raise RuntimeError(f'{path.name} の summary.csv が空です')

    def num(v, pct=False):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None
        if x != x:
            return None
        return round(100 * x, 1) if pct else int(x) if x.is_integer() else x

    now = datetime.now().isoformat(timespec='seconds')
    with db() as con:
        e = con.execute('SELECT * FROM experiments WHERE title=?', (FS_TRAIN_TITLE,)).fetchone()
        if e is None:
            con.execute('INSERT INTO experiments (title, category, description, status, class_count, columns, rows, notes, created_at, updated_at) '
                        'VALUES (?,?,?,?,?,?,?,?,?,?)',
                        (FS_TRAIN_TITLE, EXP_CATEGORY,
                         '手話文章映像から指文字の区間を見つけるモデル（指文字／それ以外）を、入れるもの（確信度だけ・特徴量だけ・特徴量＋確信度）を変えて学習したときの、'
                         '学習に使った動画でのスコア。学習が進んだかの確認用で、モデルの比較は「手話文章中の指文字単語判別」（実験001）で行う。',
                         '実施中', None, '[]', '[]', '', now, now))
            e = con.execute('SELECT * FROM experiments WHERE title=?', (FS_TRAIN_TITLE,)).fetchone()
        cols, rows = json.loads(e['columns']), json.loads(e['rows'])
        titles = {}
        for r in recs:
            data = re.sub(r'^学習データ：', '', r.get('data', ''))
            titles[r['condition']] = r.get('title', '')
            sc.write_rows(cols, rows, f"{r['condition']} {FS_DATA_SHORT.get(data, data)}",
                          {'動画数': num(r.get('videos')), 'フレーム適合率': num(r.get('frame_p'), True),
                           'フレーム再現率': num(r.get('frame_r'), True), 'フレームF1': num(r.get('frame_f1'), True),
                           '区間の再現率': num(r.get('word_recall'), True), '区間の適合率': num(r.get('region_precision'), True),
                           '指文字と判定したフレーム': num(r.get('pred_fs_frames'))})
        note = (e['notes'] or '').rstrip()
        stamp = (f"[学習結果を取り込み {datetime.now().isoformat(timespec='minutes')}] {path.name}。値は%。"
                 + '　'.join(f'{k}＝{t}' for k, t in titles.items() if t))
        if path.name not in note:                                    # 同じ結果を取り込み直したときは書き足さない
            note = (note + '\n' if note else '') + stamp
        con.execute('UPDATE experiments SET columns=?, rows=?, notes=?, updated_at=? WHERE id=?',
                    (json.dumps(cols, ensure_ascii=False), json.dumps(rows, ensure_ascii=False), note, now, e['id']))
        con.commit()
        return e['id'], path.name, len(recs)


@bp.route('/api/sentence/fs_runs')
def api_fs_runs():
    return jsonify([p.name for p in fs_runs()])


@bp.route('/api/sentence/import_fs_train', methods=['POST'])
def api_import_fs_train():
    try:
        i, name, n = import_fs_train((request.json or {}).get('run'))
        return jsonify({'id': i, 'run': name, 'rows': n})
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 400


@bp.route('/api/sentence/reflect', methods=['POST'])
def api_reflect():
    try:
        return jsonify({'id': reflect()})
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 400


@bp.route('/api/sentence/export.csv')
def api_export():
    import io
    words, all_ = load_words(), all_results()
    buf = io.StringIO()
    w = csv.writer(buf)
    head = ['video', '正解の単語']
    keys = run_keys()
    for c in keys:
        t = key_info(c)['title']
        head += [f'{t}_部分', f'{t}_区間数', f'{t}_統一', f'{t}_静止SVM', f'{t}_動作指文字']
        head += [f'{t}_{j["name"]}' for j in JUDGES.values()]
        head += [f'{t}_自動 {n} 読めた単語' for n in MODELS.values()]
    w.writerow(head)
    for v in list_videos():
        info = video_info(v, words, all_)
        row = [v, info['words'] or '']
        for c in keys:
            x = info['conditions'][c]
            d = x['data'] or {}
            rec = d.get('recognized') or {}
            row += [' '.join(f'{a}-{b - 1}' for a, b in d.get('regions', [])), len(d.get('segments', [])),
                    ''.join(y[0] for y in rec.get('unified', [])), ''.join(y[0] for y in rec.get('static', [])),
                    ''.join(y[0] for y in rec.get('dynamic', []))]
            row += [x['judgments'].get(k, '') for k in JUDGES]
            a = x.get('auto')
            row += [f"{a['models'][m]['n_found']}/{len(a['words'])}" if a and m in a['models'] else '' for m in MODELS]
        w.writerow(row)
    path = sc.DATA_DIR / 'sentence_results.csv'
    path.write_bytes(('\ufeff' + buf.getvalue()).encode('utf-8'))
    return send_file(path, mimetype='text/csv', as_attachment=True, download_name='sentence_results.csv')
