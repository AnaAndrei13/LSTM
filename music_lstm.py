import argparse
import random
import wave

import numpy as np
import torch
import torch.nn as nn
from music21 import chord, corpus, interval, note, pitch, stream, tempo

SEQ = 16 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def encode(score, mono):
    key = score.analyze("key")
    target = pitch.Pitch("C" if key.mode == "major" else "A")
    score = score.transpose(interval.Interval(key.tonic, target))
    part = score.parts[0] if mono else score.chordify()

    tokens = []
    for el in part.flatten().notesAndRests:
        dur = round(float(el.quarterLength) * 4) / 4
        if dur <= 0:
            continue
        dur = min(dur, 4.0)
        midis = [] if el.isRest else sorted({p.midi for p in el.pitches})
        if mono:
            tokens.append(f"{midis[0] if midis else 'R'}_{dur}")
        else:
            tokens += [str(m) for m in midis] or ["R"]
            tokens.append(f"D{dur}")
    return tokens


def load_songs(n, mono):
    paths = corpus.getComposer("bach")[:n]
    return [encode(corpus.parse(p), mono) for p in paths]


def make_pairs(songs, stoi, stride=1):
    X, Y = [], []
    for song in songs:
        ids = [stoi[t] for t in song]
        for i in range(0, len(ids) - 2 * SEQ + 1, stride):
            X.append(ids[i:i + SEQ])
            Y.append(ids[i + SEQ:i + 2 * SEQ])
    return torch.tensor(X), torch.tensor(Y)


# ---------- Model ----------
class Seq2Seq(nn.Module):
    def __init__(self, vocab, emb=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.encoder = nn.LSTM(emb, hidden, 2, batch_first=True, dropout=0.5)
        self.decoder = nn.LSTM(emb, hidden, 2, batch_first=True, dropout=0.5)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, src, dec_in):
        _, state = self.encoder(self.emb(src))
        y, _ = self.decoder(self.emb(dec_in), state)
        return self.out(y)


# ----------Train----------
def train(args):
    songs = load_songs(args.songs, args.mono)
    itos = sorted({t for s in songs for t in s})
    stoi = {t: i for i, t in enumerate(itos)}

    # Split 80/10/10 
    random.shuffle(songs)
    cut = max(1, len(songs) // 10)
    stride = 1 if args.mono else 3
    Xt, Yt = make_pairs(songs[:cut], stoi, stride)
    Xv, Yv = make_pairs(songs[cut:2 * cut], stoi, stride)
    X, Y = make_pairs(songs[2 * cut:], stoi, stride)
    print(f"vocabular={len(itos)} train={len(X)} val={len(Xv)} test={len(Xt)}")

    model = Seq2Seq(len(itos)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    def loss_of(x, y):
        x, y = x.to(DEVICE), y.to(DEVICE)
        # teacher forcing: decoderul primeste tokenul anterior corect
        dec_in = torch.cat([x[:, -1:], y[:, :-1]], dim=1)
        return loss_fn(model(x, dec_in).flatten(0, 1), y.flatten())

    @torch.no_grad()
    def evaluate(Xe, Ye):
        model.eval()
        total = sum(loss_of(Xe[i], Ye[i]).item() * len(i)
                    for i in torch.arange(len(Xe)).split(64))
        return total / max(1, len(Xe))

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X)).split(64):
            loss = loss_of(X[idx], Y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        val = evaluate(Xv, Yv)
        print(f"epoca {epoch}: train={total / len(X):.3f} val={val:.3f}")
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "itos": itos,
                        "seeds": X[::50], "mono": args.mono, "seq": SEQ}, args.model)

    # Test
    model.load_state_dict(torch.load(args.model, map_location=DEVICE)["model"])
    print(f"TEST: loss={evaluate(Xt, Yt):.3f} (val minim={best:.3f})")


# ---------- Generate----------
@torch.no_grad()
def sample(model, seed, length, temperature):
    """temperature < 1: predictibil; > 1: creativ."""
    model.eval()
    context, result = seed.clone().to(DEVICE), []
    while len(result) < length:
        _, state = model.encoder(model.emb(context[None]))
        token, block = context[-1:], []
        for _ in range(SEQ):
            y, state = model.decoder(model.emb(token[None]), state)
            probs = torch.softmax(model.out(y[0, -1]) / temperature, dim=-1)
            token = torch.multinomial(probs, 1)
            block.append(token.item())
        result += block
        context = torch.tensor(block, device=DEVICE)
    return result[:length]


def to_events(tokens, mono):
    events, pitches = [], []
    for t in tokens:
        if mono:
            name, dur = t.split("_")
            events.append(([] if name == "R" else [int(name)], float(dur)))
        elif t.startswith("D"):
            events.append((pitches, float(t[1:])))
            pitches = []
        elif t != "R":
            pitches.append(int(t))
    return events


def save_midi(events, path, bpm):
    s = stream.Stream([tempo.MetronomeMark(number=bpm)])
    for pitches, dur in events:
        if not pitches:
            el = note.Rest()
        else:
            el = chord.Chord(pitches)
        el.quarterLength = dur
        s.append(el)
    s.write("midi", fp=path)


def save_wav(events, path, bpm, sr=22050):
    chunks = []
    for pitches, dur in events:
        n = int(sr * dur * 60 / bpm)
        time = np.arange(n) / sr
        sound = np.zeros(n)
        for m in pitches:
            f = 440 * 2 ** ((m - 69) / 12)
            for h, amp in ((1, 1.0), (2, 0.4), (3, 0.2)):
                sound += amp * np.sin(2 * np.pi * f * h * time)
        fade = min(int(0.02 * sr), n // 2)
        env = np.exp(-1.5 * time)
        env[:fade] *= np.linspace(0, 1, fade)
        env[n - fade:] *= np.linspace(1, 0, fade)
        chunks.append(sound * env / max(1, len(pitches)))
    audio = np.concatenate(chunks)
    audio = audio / max(np.abs(audio).max(), 1e-9) * 0.8
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())


def generate(args):
    global SEQ
    ck = torch.load(args.model, map_location=DEVICE)
    SEQ = ck.get("seq", 16)
    model = Seq2Seq(len(ck["itos"])).to(DEVICE)
    model.load_state_dict(ck["model"])
    seed = ck["seeds"][random.randrange(len(ck["seeds"]))]
    length = args.length or (128 if ck["mono"] else 600)
    ids = sample(model, seed, length, args.temperature)
    events = to_events([ck["itos"][i] for i in ids], ck["mono"])
    name = f"out_{'mono' if ck['mono'] else 'poly'}_t{args.temperature}"
    save_midi(events, name + ".mid", args.bpm)
    save_wav(events, name + ".wav", args.bpm)
    print(f"salvat {name}.mid si {name}.wav")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "generate"])
    p.add_argument("--mono", action="store_true")
    p.add_argument("--songs", type=int, default=300)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--model", default=None)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--length", type=int, default=None)
    p.add_argument("--bpm", type=int, default=90)
    args = p.parse_args()
    if args.temperature <= 0:
        p.error("--temperature trebuie sa fie > 0")
    args.model = args.model or ("model_mono.pt" if args.mono else "model_poly.pt")
    if not args.mono and args.cmd == "train":
        SEQ = 48
    train(args) if args.cmd == "train" else generate(args)
