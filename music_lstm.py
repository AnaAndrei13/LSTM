"""Generare de muzica cu un LSTM sequence-to-sequence (encoder-decoder).

python music_lstm.py train
python music_lstm.py generate --temperature 0.8
Adauga --mono la ambele comenzi pentru varianta fara polifonie.
"""
import argparse
import random
import wave

import numpy as np
import torch
import torch.nn as nn
from music21 import chord, corpus, interval, note, pitch, stream, tempo

SEQ = 32  # evenimente in encoder si in decoder
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Date ----------
def encode(score, mono):
    """Piesa -> lista de tokeni 'pitch.pitch_durata' ('R' = pauza)."""
    # Transpunem in Do major / La minor ca sa micsoram vocabularul
    key = score.analyze("key")
    target = pitch.Pitch("C" if key.mode == "major" else "A")
    score = score.transpose(interval.Interval(key.tonic, target))
    part = score.parts[0] if mono else score.chordify()

    tokens = []
    for el in part.flatten().notesAndRests:
        dur = round(float(el.quarterLength) * 4) / 4
        if dur <= 0:
            continue
        if el.isRest:
            name = "R"
        else:
            name = ".".join(str(m) for m in sorted({p.midi for p in el.pitches}))
        tokens.append(f"{name}_{min(dur, 4.0)}")
    return tokens


def load_songs(n, mono):
    paths = corpus.getComposer("bach")[:n]
    return [encode(corpus.parse(p), mono) for p in paths]


def make_pairs(songs, stoi):
    """X = SEQ evenimente, Y = urmatoarele SEQ evenimente."""
    X, Y = [], []
    for song in songs:
        ids = [stoi[t] for t in song]
        for i in range(0, len(ids) - 2 * SEQ + 1, 4):
            X.append(ids[i:i + SEQ])
            Y.append(ids[i + SEQ:i + 2 * SEQ])
    return torch.tensor(X), torch.tensor(Y)


# ---------- Model ----------
class Seq2Seq(nn.Module):
    def __init__(self, vocab, emb=128, hidden=256):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.encoder = nn.LSTM(emb, hidden, 2, batch_first=True, dropout=0.3)
        self.decoder = nn.LSTM(emb, hidden, 2, batch_first=True, dropout=0.3)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, src, dec_in):
        _, state = self.encoder(self.emb(src))
        y, _ = self.decoder(self.emb(dec_in), state)
        return self.out(y)


# ---------- Antrenare ----------
def train(args):
    songs = load_songs(args.songs, args.mono)
    itos = sorted({t for s in songs for t in s})
    stoi = {t: i for i, t in enumerate(itos)}

    # Split pe piese, ca ferestrele din validare sa nu se suprapuna cu train
    random.shuffle(songs)
    cut = max(1, len(songs) // 10)
    Xv, Yv = make_pairs(songs[:cut], stoi)
    X, Y = make_pairs(songs[cut:], stoi)
    print(f"vocabular={len(itos)} train={len(X)} val={len(Xv)}")

    model = Seq2Seq(len(itos)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    def loss_of(x, y):
        x, y = x.to(DEVICE), y.to(DEVICE)
        # teacher forcing: decoderul primeste tokenul anterior corect
        dec_in = torch.cat([x[:, -1:], y[:, :-1]], dim=1)
        return loss_fn(model(x, dec_in).flatten(0, 1), y.flatten())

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
        model.eval()
        with torch.no_grad():
            val = loss_of(Xv, Yv).item() if len(Xv) else total / len(X)
        print(f"epoca {epoch}: train={total / len(X):.3f} val={val:.3f}")
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "itos": itos,
                        "seeds": X[::50], "mono": args.mono}, args.model)


# ---------- Generare ----------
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


def parse(token):
    name, dur = token.split("_")
    pitches = [] if name == "R" else [int(p) for p in name.split(".")]
    return pitches, float(dur)


def save_midi(tokens, path, bpm):
    s = stream.Stream([tempo.MetronomeMark(number=bpm)])
    for t in tokens:
        pitches, dur = parse(t)
        if not pitches:
            el = note.Rest()
        else:
            el = chord.Chord(pitches)
        el.quarterLength = dur
        s.append(el)
    s.write("midi", fp=path)


def save_wav(tokens, path, bpm, sr=22050):
    """Sintetizator simplu: fundamentala + 2 armonice, cu fade."""
    chunks = []
    for t in tokens:
        pitches, dur = parse(t)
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
    ck = torch.load(args.model, map_location=DEVICE)
    model = Seq2Seq(len(ck["itos"])).to(DEVICE)
    model.load_state_dict(ck["model"])
    seed = ck["seeds"][random.randrange(len(ck["seeds"]))]
    ids = sample(model, seed, args.length, args.temperature)
    tokens = [ck["itos"][i] for i in ids]
    name = f"out_{'mono' if ck['mono'] else 'poly'}_t{args.temperature}"
    save_midi(tokens, name + ".mid", args.bpm)
    save_wav(tokens, name + ".wav", args.bpm)
    print(f"salvat {name}.mid si {name}.wav")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "generate"])
    p.add_argument("--mono", action="store_true")
    p.add_argument("--songs", type=int, default=300)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--model", default=None)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--bpm", type=int, default=90)
    args = p.parse_args()
    if args.temperature <= 0:
        p.error("--temperature trebuie sa fie > 0")
    args.model = args.model or ("model_mono.pt" if args.mono else "model_poly.pt")
    train(args) if args.cmd == "train" else generate(args)
