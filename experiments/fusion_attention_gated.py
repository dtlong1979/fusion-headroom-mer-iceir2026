from __future__ import annotations
import argparse
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
H = _load('headroom_main', 'mosi_mosei_headroom.py')
MF = _load('midfusion', 'mosi_mosei_midfusion.py')
MC = _load('meld_context', 'meld_context.py')
P = _load('paired_stats', 'paired_stats.py')
METRICS = ('acc', 'w_f1', 'macro_f1', 'kappa')

class _ModalityEncoders(nn.Module):

    def __init__(self, dims: list[int], hidden: int, dropout: float):
        super().__init__()
        self.dims = dims
        self.width = 2 * hidden
        self.drop_in = nn.Dropout(dropout)
        self.encoders = nn.ModuleList([nn.LSTM(d, hidden, batch_first=True, bidirectional=True) for d in dims])
        self.drop_out = nn.Dropout(dropout)

    def encode(self, x, lengths) -> list[torch.Tensor]:
        z = self.drop_in(x)
        outs, start = ([], 0)
        for d, enc in zip(self.dims, self.encoders):
            block = z[..., start:start + d]
            start += d
            packed = nn.utils.rnn.pack_padded_sequence(block, lengths.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = enc(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
            outs.append(h)
        return outs

class GatedFusionLSTM(_ModalityEncoders):

    def __init__(self, dims: list[int], num_classes: int, hidden: int=100, dropout: float=0.5):
        super().__init__(dims, hidden, dropout)
        self.proj = nn.ModuleList([nn.Linear(self.width, self.width) for _ in dims])
        self.gate = nn.Linear(self.width * len(dims), self.width * len(dims))
        self.head = nn.Linear(self.width, num_classes)

    def gate_weights(self, outs: list[torch.Tensor]) -> torch.Tensor:
        raw = self.gate(torch.cat(outs, dim=-1))
        shape = (*raw.shape[:2], len(self.dims), self.width)
        return torch.softmax(raw.view(shape), dim=2)

    def forward(self, x, lengths):
        outs = self.encode(x, lengths)
        h = torch.stack([torch.tanh(p(o)) for p, o in zip(self.proj, outs)], dim=2)
        fused = (self.gate_weights(outs) * h).sum(dim=2)
        return self.head(self.drop_out(fused))

class CrossAttentionFusionLSTM(_ModalityEncoders):

    def __init__(self, dims: list[int], num_classes: int, hidden: int=100, dropout: float=0.5, heads: int=4, attn_dropout: float=0.1):
        super().__init__(dims, hidden, dropout)
        self.pairs = [(t, s) for t in range(len(dims)) for s in range(len(dims)) if s != t]
        self.attn = nn.ModuleList([nn.MultiheadAttention(self.width, heads, dropout=attn_dropout, batch_first=True) for _ in self.pairs])
        self.norm = nn.ModuleList([nn.LayerNorm(self.width) for _ in dims])
        self.head = nn.Linear(self.width * len(dims), num_classes)

    def forward(self, x, lengths):
        outs = self.encode(x, lengths)
        padding = torch.arange(x.shape[1]).unsqueeze(0) >= lengths.unsqueeze(1)
        attended: list[list[torch.Tensor]] = [[] for _ in self.dims]
        for (t, s), layer in zip(self.pairs, self.attn):
            a, _ = layer(outs[t], outs[s], outs[s], key_padding_mask=padding, need_weights=False)
            attended[t].append(a)
        fused = [norm(o + torch.stack(a).mean(0)) for norm, o, a in zip(self.norm, outs, attended)]
        return self.head(self.drop_out(torch.cat(fused, dim=-1)))
STYLES = {'gated': GatedFusionLSTM, 'attention': CrossAttentionFusionLSTM}

def load_corpus(corpus: str, root: Path) -> dict:
    if corpus == 'MOSI':
        return H.load_mosi(root)
    if corpus == 'MOSEI':
        return H.load_mosei(root / 'unimodal_mosei_3way.pickle')
    if corpus == 'MELD':
        return MC.load_meld_frozen(root / 'MELD' / 'meld_frozen_bert_wavlm.pkl')
    raise ValueError(corpus)

def evaluate(corpus: str, data: dict, style: str, seeds: list[int]) -> dict:
    y_tr, y_te = (torch.from_numpy(a) for a in data['y'])
    m_tr, m_te = (torch.from_numpy(a) for a in data['mask'])
    modalities = tuple((m for m in H.MODALITIES if m in data['feats']))
    dims = [data['feats'][m][0].shape[-1] for m in modalities]
    tr, te = H.assemble(data, modalities)
    tr, te = H.standardise(tr, te, data['mask'][0])
    x_tr, x_te = (torch.from_numpy(tr), torch.from_numpy(te))
    scores, val_scores, t0 = ([], [], time.time())
    for s in seeds:
        sc, vsc = MF.train_mid(x_tr, y_tr, m_tr, x_te, y_te, m_te, dims, data['num_classes'], s, model_cls=STYLES[style])
        scores.append(sc)
        val_scores.append(vsc)
        print(f"  {corpus} {style} seed {s}: acc={sc['acc'] * 100:.2f} wF1={sc['w_f1'] * 100:.2f} ({time.time() - t0:.0f}s)", flush=True)
    agg = H.aggregate(scores)
    agg['validation'] = H.aggregate(val_scores)
    agg.update({'per_modality_dims': dims, 'hidden': 100, 'dropout': 0.5, 'seconds': round(time.time() - t0, 1)})
    return agg

def baseline_runs(results: Path) -> dict:
    fixed = {c['corpus']: c for c in json.loads((results / 'headroom_mosi_mosei_20seeds.json').read_text())}
    out = {}
    for corpus, mid_file in (('MOSI', 'headroom_mosi_mid_20seeds.json'), ('MOSEI', 'headroom_mosei_mid_20seeds.json')):
        runs = dict(fixed[corpus]['runs'])
        runs['fused-mid (T+A+V)'] = json.loads((results / mid_file).read_text())[corpus]
        out[corpus] = runs
    out['MELD'] = json.loads((results / 'meld_headroom_20seeds.json').read_text())['runs']
    return out

def paired(runs: dict, a: str, b: str, metric: str) -> dict:
    x, y = (np.array(runs[k][metric]['runs']) for k in (a, b))
    st = P.paired(x, y)
    return {'H': st['mean'], 'ci95_bootstrap': st['ci95_bootstrap'], 'p_permutation': st['p_permutation'], 'dz': st['dz'], 'n_seeds': st['n']}

def report(results: Path, out_path: Path) -> None:
    base = baseline_runs(results)
    summary = {}
    for corpus, runs in base.items():
        added = json.loads((results / f'fusion_attn_gated_{corpus.lower()}.json').read_text())
        modalities = tuple((m for m in H.MODALITIES if m in runs))
        tag = '+'.join((m[0].upper() for m in modalities))
        previous = [k for k in runs if k.startswith('fused')]
        merged = dict(runs)
        for style, agg in added.items():
            merged[f'fused-{style} ({tag})'] = agg
        extended = [k for k in merged if k.startswith('fused')]
        rec = {'modalities': modalities, 'metrics': {}}
        print(f'\n### {corpus}')
        for metric in METRICS:
            scale = 1 if metric == 'kappa' else 100
            old = H.headroom(merged, previous, metric, modalities)
            new = H.headroom(merged, extended, metric, modalities)
            uni = new['best_unimodal']
            per_style = {}
            for f in extended:
                per_style[f] = paired(merged, f, uni, metric)
                per_style[f].update(test=merged[f][metric]['mean'], held_out=merged[f]['validation'][metric]['mean'])
            selected = paired(merged, new['best_fusion'], uni, metric)
            rec['metrics'][metric] = {'best_unimodal': uni, 'unimodal_test': merged[uni][metric]['mean'], 'selected_three_styles': old['best_fusion'], 'H_three_styles': old['H'], 'selected_five_styles': new['best_fusion'], 'H_five_styles': new['H'], 'selected_stats': selected, 'per_style': per_style, 'H_if_selected_on_test': new['H_if_selected_on_test']}
            print(f" {metric}: {uni} {merged[uni][metric]['mean'] * scale:.3f}; three styles {old['best_fusion']} H={old['H'] * scale:+.3f}; five styles {new['best_fusion']} H={new['H'] * scale:+.3f} CI [{selected['ci95_bootstrap'][0] * scale:+.3f}, {selected['ci95_bootstrap'][1] * scale:+.3f}] p={selected['p_permutation']:.3f}")
            for f, s in per_style.items():
                print(f"     {f:24s} held-out {s['held_out'] * scale:7.3f} test {s['test'] * scale:7.3f} H {s['H'] * scale:+.3f} [{s['ci95_bootstrap'][0] * scale:+.3f}, {s['ci95_bootstrap'][1] * scale:+.3f}] p={s['p_permutation']:.3f}")
        summary[corpus] = rec
    out_path.write_text(json.dumps(summary, indent=2))
    print(f'\nwritten {out_path}')

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    run = sub.add_parser('run')
    run.add_argument('--corpus', choices=('MOSI', 'MOSEI', 'MELD'), required=True)
    run.add_argument('--data', type=Path, required=True)
    run.add_argument('--seeds', type=int, default=20)
    run.add_argument('--styles', default='gated,attention')
    run.add_argument('--out', type=Path, required=True)
    rep = sub.add_parser('report')
    rep.add_argument('--results', type=Path, default=Path('results'))
    rep.add_argument('--out', type=Path, default=Path('results/fusion_attn_gated_summary.json'))
    args = ap.parse_args()
    if args.cmd == 'report':
        report(args.results, args.out)
        return
    torch.set_num_threads(4)
    data = load_corpus(args.corpus, args.data)
    seeds = list(range(args.seeds))
    out = {style: evaluate(args.corpus, data, style, seeds) for style in args.styles.split(',')}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f'written {args.out}')
if __name__ == '__main__':
    main()
