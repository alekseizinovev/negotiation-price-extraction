from collections import defaultdict
import inspect

import numpy as np
from catboost import Pool
from scipy.sparse import hstack
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from avito_features import SEED, competitor_features

_LR_PARAMS = inspect.signature(LogisticRegression.__init__).parameters
STAGE1_HEADS = ('p_all', 'p_easy', 'p_svm', 'p_chat', 'p_nb')


def _make_lr(c_val: float = 2.5, max_iter: int = 300) -> LogisticRegression:
    if 'alpha' in _LR_PARAMS:
        return LogisticRegression(alpha=1.0 / c_val, solver='lbfgs', tol=1e-5, max_iter=max_iter)
    return LogisticRegression(C=c_val, solver='lbfgs', tol=1e-5, max_iter=max_iter)


def side_ngrams_v2(text: str):
    """Раздельные символьные n-граммы слева и справа от цены с вертикальным префиксом."""
    vert, _, body = text.partition(' || ')
    left, _, right = body.rpartition(' @ ')
    for side, window in (('L', left[::-1]), ('R', right)):
        window = window.strip()[:45]
        for size in (2, 3, 4):
            for start in range(len(window) - size + 1):
                frag = window[start:start + size]
                yield side + frag
                if start < 4:
                    yield side + '^' + frag
                if start < 3 and size == 3:
                    yield vert + '_' + side + frag


def clean_train_rows(raw_rows, excluded_payloads=None):
    """Воспроизводит стандартную очистку train (удаление дублей и противоречий)."""
    by_chat = defaultdict(list)
    for row in raw_rows:
        by_chat[row['chat_id']].append(row)
    clean = []
    for group in by_chat.values():
        if all(r == group[0] for r in group):
            if excluded_payloads is None or group[0]['payload'] not in excluded_payloads:
                clean.append(group[0])
    return clean


def pick_predictions(n_chats, chat_ids, prices, scores, thresholds):
    predictions = np.full(n_chats, 'NONE', dtype=object)
    if not len(chat_ids):
        return predictions
    borders = np.r_[0, np.flatnonzero(np.diff(chat_ids)) + 1, len(chat_ids)]
    for start, stop in zip(borders[:-1], borders[1:]):
        chat = chat_ids[start]
        best = start + np.argmax(scores[start:stop])
        if scores[best] >= thresholds[chat]:
            predictions[chat] = prices[best]
    return predictions


class Stage1TextBundle:
    """Чисто-текстовый Stage-1 (5 TF-IDF векторизаторов + 5 линейных голов)."""

    def __init__(self):
        self.v_side = TfidfVectorizer(analyzer=side_ngrams_v2, min_df=4, max_features=85000, sublinear_tf=True, dtype=np.float32)
        self.v_ctx = TfidfVectorizer(token_pattern=r'[\w]+|[@#?!]', ngram_range=(1, 2), min_df=4, max_features=60000, sublinear_tf=True, dtype=np.float32)
        self.v_sctx = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=6, max_features=45000, sublinear_tf=True, dtype=np.float32)
        self.v_chat_w = TfidfVectorizer(token_pattern=r'[\w]+|[#?!]', ngram_range=(1, 2), min_df=4, max_features=45000, sublinear_tf=True, dtype=np.float32)
        self.v_chat_c = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=8, max_features=45000, sublinear_tf=True, dtype=np.float32)
        self.lr_all = None
        self.lr_easy = None
        self.svm_all = None
        self.nb_all = None
        self.lr_chat = None

    def fit(self, ds, rows, y_cand, y_chat, fit_chats=None):
        chat = ds['chat']
        if fit_chats is None:
            fit_chats = np.arange(len(rows))
            fit_ix = np.arange(len(chat))
        else:
            fit_ix = np.flatnonzero(np.isin(chat, fit_chats))

        X_fit = hstack([
            self.v_side.fit_transform([ds['side_v'][i] for i in fit_ix]) * 2.2,
            self.v_ctx.fit_transform([ds['context'][i] for i in fit_ix]) * 1.4,
            self.v_sctx.fit_transform([ds['seller_ctx'][i] for i in fit_ix]) * 1.1,
        ], format='csr')
        Xc_fit = hstack([
            self.v_chat_w.fit_transform([ds['chat_texts'][c] for c in fit_chats]) * 1.4,
            self.v_chat_c.fit_transform([ds['chat_texts'][c] for c in fit_chats]) * 1.0,
        ], format='csr')

        y_f = y_cand[fit_ix]
        easy_mask = np.array([rows[chat[i]]['target'] in ('NONE', ds['price'][i]) for i in fit_ix])

        with threadpool_limits(limits=1, user_api='blas'):
            self.lr_all = _make_lr(c_val=2.5).fit(X_fit, y_f)
            self.lr_easy = _make_lr(c_val=2.5).fit(X_fit[easy_mask], y_f[easy_mask])
            self.svm_all = LinearSVC(C=0.22, dual=True, max_iter=2000, random_state=SEED).fit(X_fit, y_f)
            self.nb_all = ComplementNB(alpha=0.5).fit(X_fit, y_f)
            self.lr_chat = _make_lr(c_val=2.0).fit(Xc_fit, y_chat[fit_chats])
        return self

    def predict(self, ds, n_rows, qry_chats=None):
        chat = ds['chat']
        if qry_chats is None:
            qry_ix = np.arange(len(chat))
            active_chats = np.unique(chat)
        else:
            qry_ix = np.flatnonzero(np.isin(chat, qry_chats))
            active_chats = np.unique(chat[qry_ix])

        if len(qry_ix) == 0:
            return {h: np.zeros(0, dtype=np.float32) for h in STAGE1_HEADS}

        X_q = hstack([
            self.v_side.transform([ds['side_v'][i] for i in qry_ix]) * 2.2,
            self.v_ctx.transform([ds['context'][i] for i in qry_ix]) * 1.4,
            self.v_sctx.transform([ds['seller_ctx'][i] for i in qry_ix]) * 1.1,
        ], format='csr')
        # Векторизуем chat_texts ТОЛЬКО для чатов, в которых есть хотя бы 1 кандидат!
        Xc_q = hstack([
            self.v_chat_w.transform([ds['chat_texts'][c] for c in active_chats]) * 1.4,
            self.v_chat_c.transform([ds['chat_texts'][c] for c in active_chats]) * 1.0,
        ], format='csr')

        with threadpool_limits(limits=1, user_api='blas'):
            p_all = self.lr_all.predict_proba(X_q)[:, 1]
            p_easy = self.lr_easy.predict_proba(X_q)[:, 1]
            p_svm = expit(2.5 * self.svm_all.decision_function(X_q))
            p_nb = self.nb_all.predict_proba(X_q)[:, 1]
            p_chat_active = self.lr_chat.predict_proba(Xc_q)[:, 1]

        chat_to_p = np.zeros(n_rows, dtype=np.float32)
        chat_to_p[active_chats] = p_chat_active
        p_chat_cand = chat_to_p[chat[qry_ix]]
        return {
            'p_all': p_all.astype(np.float32),
            'p_easy': p_easy.astype(np.float32),
            'p_svm': p_svm.astype(np.float32),
            'p_nb': p_nb.astype(np.float32),
            'p_chat': p_chat_cand.astype(np.float32),
        }


def build_stage2_matrix(ds, ix, score_dict):
    cols = []
    for h in STAGE1_HEADS:
        s = score_dict[h]
        cols.append(s)
        cols.append(logit(np.clip(s, 1e-4, 1 - 1e-4)))
    cols.append(score_dict['p_all'] * score_dict['p_chat'])
    cols.append(score_dict['p_easy'] * score_dict['p_chat'])
    cols.append(score_dict['p_easy'] - score_dict['p_all'])
    raw_s = np.column_stack(cols).astype(np.float32)

    comp = competitor_features(
        ds['chat'][ix], ds['amount'][ix], ds['price'][ix],
        {'p_all': score_dict['p_all'], 'p_easy': score_dict['p_easy'], 'p_svm': score_dict['p_svm']},
    )
    chat_sub = ds['chat'][ix]
    pa = score_dict['p_all']
    pe = score_dict['p_easy']
    borders = np.r_[0, np.flatnonzero(np.diff(chat_sub)) + 1, len(chat_sub)]
    chat_agg = np.zeros((len(ix), 6), dtype=np.float32)
    for a, b in zip(borders[:-1], borders[1:]):
        pa_g, pe_g = pa[a:b], pe[a:b]
        la = logit(np.clip(pa_g, 1e-4, 1 - 1e-4)); la -= la.max()
        le = logit(np.clip(pe_g, 1e-4, 1 - 1e-4)); le -= le.max()
        chat_agg[a:b, 0] = np.exp(la) / np.exp(la).sum()
        chat_agg[a:b, 1] = np.exp(le) / np.exp(le).sum()
        chat_agg[a:b, 2] = pa_g.max()
        chat_agg[a:b, 3] = pa_g.sum()
        chat_agg[a:b, 4] = pe_g.max()
        chat_agg[a:b, 5] = float(b - a)
    return np.column_stack([raw_s, comp, chat_agg, ds['features'][ix]]).astype(np.float32)


def build_qsm_pool(X, chat_ids, score_dict, verts, y=None):
    unique, first, inv = np.unique(chat_ids, return_index=True, return_inverse=True)
    n_groups, n_real = len(unique), len(chat_ids)
    pa, pe, ps, pc = score_dict['p_all'], score_dict['p_easy'], score_dict['p_svm'], score_dict['p_chat']
    borders = np.r_[first, n_real]
    grp_summ = np.zeros((n_groups, 18), dtype=np.float32)
    for g in range(n_groups):
        a, b = borders[g], borders[g + 1]
        v = verts[a]
        pa_g, pe_g, ps_g = pa[a:b], pe[a:b], ps[a:b]
        pc_g = pc[a]
        grp_summ[g] = [
            float(v == 'Goods'), float(v == 'Transport'), float(v == 'Realty'), float(v == 'Services'),
            pc_g, logit(np.clip(pc_g, 1e-4, 1 - 1e-4)),
            pa_g.max(), pa_g.sum(), pa_g.mean(),
            pe_g.max(), pe_g.sum(), ps_g.max(), pa_g.max(),
            float(b - a),
            float((pa_g > 0.25).sum()),
            float((pe_g > 0.35).sum()),
            float(1.0 - pa_g.max()),
            float(1.0 - pc_g),
        ]

    d = X.shape[1]
    total_rows = n_real + n_groups
    sentinel_pos = first + np.arange(n_groups)
    real_pos = np.arange(n_real) + inv + 1
    M = np.zeros((total_rows, d + 19), dtype=np.float32)
    M[real_pos, :d] = X
    M[real_pos, d:d + 18] = grp_summ[inv]
    M[real_pos, d + 18] = 0.0
    M[sentinel_pos, d:d + 18] = grp_summ
    M[sentinel_pos, d + 18] = 1.0

    labels = None
    if y is not None:
        labels = np.zeros(total_rows, dtype=np.float32)
        labels[real_pos] = y
        has_pos = np.maximum.reduceat(y, first)
        labels[sentinel_pos] = np.clip(1.0 - has_pos, 0.0, 1.0).astype(np.float32)

    groups = np.repeat(np.arange(n_groups, dtype=np.int32), np.diff(borders) + 1)
    return Pool(M, label=labels, group_id=groups), real_pos, sentinel_pos[inv]


def qsm_predict_probs(model, X, chat_ids, score_dict, verts, n_threads=4):
    if len(chat_ids) == 0:
        return np.zeros(0, dtype=np.float64)
    pool, real_p, none_p = build_qsm_pool(X, chat_ids, score_dict, verts, y=None)
    sc = model.predict(pool, thread_count=n_threads)
    borders = np.r_[0, np.flatnonzero(np.diff(chat_ids)) + 1, len(chat_ids)]
    probs = np.zeros(len(chat_ids), dtype=np.float64)
    for a, b in zip(borders[:-1], borders[1:]):
        all_s = np.append(sc[real_p[a:b]], sc[none_p[a]])
        all_s -= all_s.max()
        ex = np.exp(all_s)
        probs[a:b] = ex[:-1] / ex.sum()
    return probs
