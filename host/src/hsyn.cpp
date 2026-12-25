/* Sony's hardware synthesizer, natively (ps2host/hsyn.h). Addresses in the
   comments are modhsyn 1.04's (module offsets), where its behaviour was read. */

#include "ps2host/hsyn.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "ps2host/libsd.h"
#include "ps2host/mixer.h"
#include "sound_check.h"

namespace ps2host::hsyn {

namespace {

using s32 = std::int32_t;
using s8 = std::int8_t;
using u16 = std::uint16_t;
using s16 = std::int16_t;
namespace sd = ps2host::libsd;
namespace e = ps2host::libsd::entry;

u32 Le32(const u8* p) { return u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24; }
u16 Le16(const u8* p) { return u16(p[0] | p[1] << 8); }

/* A bank: the HD and where its chunks are; the BD's place in sound memory -
   for the port's own mixer, the BD itself and its samples decoded, each as it
   is first played. */
struct Bank {
    std::vector<u8> hd;
    std::shared_ptr<const std::vector<u8>> bd;          // (one for all the parts that have the bank)
    std::map<u32, mixer::SamplePtr> samples;
    u32 spu = 0;
    u32 prog = 0, sset = 0, smpl = 0, vagi = 0;     // the chunks' offsets in the HD
    bool ok = false;

    /* Entry `i` of the chunk at `chunk` (its table: max index +0xC, offsets from +0x10). */
    const u8* Entry(u32 chunk, u32 i) const {
        if (!chunk || chunk + 0x10 > hd.size()) return nullptr;
        const u32 most = Le32(&hd[chunk + 0xC]);
        if (i > most || chunk + 0x10 + 4 * i + 4 > hd.size()) return nullptr;
        const u32 off = Le32(&hd[chunk + 0x10 + 4 * i]);
        if (off == 0xFFFFFFFFu || chunk + off >= hd.size()) return nullptr;
        return &hd[chunk + off];
    }
};

/* The bank's sample at `at` in its BD, for the mixer. */
mixer::SamplePtr SampleAt(Bank& b, u32 at);

struct Channel {
    int prog = 0;
    u32 vol = 100 * 128 / 127, expr = 128;          // CC7, CC11 as 0-128
    s32 pan = 0;                                    // CC10 - 0x40
    s32 bend = 0;                                   // E0 - 0x2000
    bool damper = false;
    int nrpn_msb = 0x7F, nrpn_lsb = 0x7F;
    // The next note's own volume, pan and bend (F9 0/1/2), 0xFF / 0xFFFF unset.
    u32 next_vol = 0xFF, next_pan = 0xFF, next_bend = 0xFFFF;
};

struct Port {
    u32 volume = 0x100;
    Channel ch[16];
    Bank bank;
    std::vector<u8> messages;                       // modmsin's buffer: what came since the last tick
};

enum State { kFree, kQueued, kHeld, kDamper, kReleased };

struct Voice {
    int state = kFree;
    int core = 0, index = 0;
    int port = 0, ch = 0, key = 0, id = 0xFF, vel = 0, prio = 0;
    const u8* prog = nullptr;
    const u8* split = nullptr;
    const u8* sset = nullptr;
    const u8* smpl = nullptr;
    const u8* vagi = nullptr;
    u32 spu_address = 0;
    // This note's own volume (0-128), pan (raw), bend (raw); 0xFF/0xFFFF: the channel's.
    u32 note_vol = 0xFF, note_pan = 0xFF, note_bend = 0xFFFF;
    u32 voll = 0xFFFFFFFF, volr = 0xFFFFFFFF, pitch = 0xFFFFFFFF;   // as last written
    int since_kon = 0;
    unsigned long long age = 0;
};

struct Synth {
    Port ports[kPorts];
    Voice voices[2][24];
    std::deque<int> free[2];                        // each core's free voices, the next at the front
    std::vector<Voice*> queue;                      // to key on, in order
    u32 dry_l[2] = {}, dry_r[2] = {}, wet_l[2] = {}, wet_r[2] = {};   // the VMIX masks as written
    u32 noise[2] = {0, 0};
    bool mono = false;
    struct Effect { u32 mode = 0; s32 depth = 0; u32 delay = 0, feedback = 0; } effect[2];
    unsigned long long counter = 0;
};

Synth*& Of(int part) {
    static Synth* of[mixer::kParts] = {new Synth};      // (kept: the sound worker runs to the program's end)
    if (!of[part]) of[part] = new Synth;
    return of[part];
}
/* The synthesizer of the mixer's part in use. */
Synth& Y() { return *Of(mixer::PartInUse()); }

void Warn(const char* what) {
    static int count = 0;
    if (count++ < 16) std::fprintf(stderr, "hsyn: %s (not modelled)\n", what);
}

// ---------------------------------------------------------------- volume, pan, pitch

/* modhsyn's velocity curves (0x4800): 0 v, 1 128-v, 2 v*v/127, 3 128-v*v/127,
   4 128-(128-v)^2/127, 5 (128-v)^2/127; 6-9 as 0-3. */
u32 Curve(int vel, int type) {
    type &= 0x0F;
    if (type >= 6 && type <= 9) type -= 6;
    const int v = vel, w = 128 - vel;
    switch (type) {
    case 1: return u32(w);
    case 2: return u32(std::max(1, v * v / 127));
    case 3: return u32(128 - v * v / 127);
    case 4: return u32(128 - w * w / 127);
    case 5: return u32(w * w / 127);
    default: return u32(v);
    }
}

/* The voice's VOLL and VOLR (0x4800). */
void Volume(const Voice& v, u32* left, u32* right) {
    const Synth& y = Y();
    const Port& port = y.ports[v.port];
    const Channel& c = port.ch[v.ch];
    const u32 base = u32(v.prog[6]) * v.split[0x10] * v.smpl[0x10] * Curve(v.vel, v.sset[0]) >> 14;
    const u32 expr = v.note_vol != 0xFF ? v.note_vol : c.expr;
    const u32 amp = (c.vol * expr * base >> 14) * port.volume >> 8;
    s32 p = s32(v.prog[7]) + v.split[0x11] + v.smpl[0xD] - 0x80;
    p = std::clamp(p, 0, 127);
    p += (v.note_pan != 0xFF ? s32(v.note_pan) - 0x40 : c.pan);
    p -= 0x40;
    u32 l = 0x80, r = 0x80;
    if (!y.mono) {
        if (p > 0) l = p >= 63 ? 0 : u32((63 - p) * 128 / 63);
        if (p < 0) r = p <= -63 ? 0 : u32((p + 63) * 128 / 63);
    }
    *left = std::min<u32>(amp * l >> 7, 0x3FFF);
    *right = std::min<u32>(amp * r >> 7, 0x3FFF);
}

/* The voice's PITCH (0x45A8). */
u32 Pitch(const Voice& v) {
    const Channel& c = Y().ports[v.port].ch[v.ch];
    s32 key = v.key + s8(v.prog[8]) + s8(v.split[0x12]);
    const s32 raw = v.note_bend != 0xFFFF ? s32(v.note_bend) - 0x2000 : c.bend;
    const s32 range = raw >= 0 ? Le16(v.split + 8) : Le16(v.split + 6);
    s32 fine = s8(v.prog[9]) + s8(v.smpl[0xC]) + s8(v.split[0x13]) + (raw * range >> 13);
    key += fine >> 7;                               // (a whole semitone carried)
    fine &= 127;
    const u32 rate = Le16(v.vagi + 4);
    const u32 pitch = sd::Note2Pitch(v.smpl[0xB], 0, u32(key), u32(fine));
    return std::min<u32>(u32((unsigned long long)pitch * (rate * 65536u / 48000u) >> 16), 0x3FFF);
}

mixer::SamplePtr SampleAt(Bank& b, u32 at) {
    mixer::SamplePtr& s = b.samples[at];
    if (!s) {
        s = b.bd && at < b.bd->size() ? mixer::DecodeAdpcm(&(*b.bd)[at], b.bd->size() - at) : mixer::DecodeAdpcm(nullptr, 0);
        if (s->ended_early) Warn("a sample without an end");
    }
    return s;
}

// ---------------------------------------------------------------- the voices' player
// The SPU2's model through libsd (written as the module wrote it), the port's
// own mixer (ps2host/mixer.h), or - a test's - both.

float Gain(u32 volume) { return float(volume) / 16384.0f; }      // (VOLL's 0x3FFF: full)

void KeyOff(u32 core, u32 voices) {
    if (mixer::Spu2()) sd::SetSwitch(e::kKeyOff | core, voices);
    if (mixer::Native())
        for (int i = 0; i < 24; ++i)
            if (voices & (1u << i)) mixer::Main().Release(int(core), i);
}

/* A voice's envelope now, 0 to 0x7FFF; whether its sample has ended. */
u32 LevelOf(const Voice& v) {
    if (!mixer::Spu2()) return u32(mixer::Main().Level(v.core, v.index));
    const u32 level = sd::GetParam(e::kEnvx | e::Voice(0, u32(v.core), u32(v.index)));
    if (mixer::Native()) sound_check::Same("level", v.core, v.index, int(level), mixer::Main().Level(v.core, v.index));
    return level;
}
bool EndedOf(const Voice& v) {
    if (!mixer::Spu2()) return mixer::Main().Ended(v.core, v.index);
    const bool ended = (sd::GetSwitch(e::kEndX | u32(v.core)) >> v.index) & 1;
    // (A voice let go is freed by its level alone; the SPU2's runs on after its end, the mixer's does not.)
    if (mixer::Native() && v.state != kReleased) sound_check::Same("end", v.core, v.index, ended, mixer::Main().Ended(v.core, v.index));
    return ended;
}

void Write(Voice& v) {
    u32 l, r;
    Volume(v, &l, &r);
    const u32 p = Pitch(v);
    const u32 at = e::Voice(0, u32(v.core), u32(v.index));
    if (l != v.voll || r != v.volr) {
        if (mixer::Spu2()) {
            sd::SetParam(e::kVolL | at, l);
            sd::SetParam(e::kVolR | at, r);
        }
        if (mixer::Native()) mixer::Main().Gains(v.core, v.index, Gain(l), Gain(r));
        v.voll = l;
        v.volr = r;
    }
    if (p != v.pitch) {
        if (mixer::Spu2()) sd::SetParam(e::kPitch | at, p);
        if (mixer::Native()) mixer::Main().Rate(v.core, v.index, p / 4096.0);
        v.pitch = p;
    }
}

// ---------------------------------------------------------------- voices

void Free(Voice& v) {
    v.state = kFree;
    Y().free[v.core].push_back(v.index);
}

/* A voice cut at once (0x6354, a steal): released fast, freed. */
void Cut(Voice& v, bool free) {
    const u32 at = e::Voice(0, u32(v.core), u32(v.index));
    if (mixer::Spu2()) {
        sd::SetParam(e::kAdsr2 | at, 0xC021);
        sd::SetSwitch(e::kKeyOff | u32(v.core), 1u << v.index);
    }
    if (mixer::Native()) mixer::Main().Cut(v.core, v.index);
    if (free) Free(v);
}

/* A free voice for a sample of priority `prio` on the core its flags ask
   (0x6CBC): the core's next free one; else one stolen (0x6D60). */
Voice* Allocate(const u8* smpl, int prio) {
    Synth& y = Y();
    const u8 flags = smpl[0x29];
    int core = (flags & 0x30) == 0x10 ? 0 : (flags & 0x30) == 0x20 ? 1 : (y.free[1].size() > y.free[0].size() ? 1 : 0);
    if (!y.free[core].empty()) {
        const int index = y.free[core].front();
        y.free[core].pop_front();
        return &y.voices[core][index];
    }
    // A voice to take: released before sustained before held, of a priority
    // no higher, the quietest of the lowest class.
    Voice* best = nullptr;
    for (Voice& v : y.voices[core]) {
        if (v.state == kFree || v.state == kQueued || v.prio > prio) continue;
        const int cls = v.state == kReleased ? 0 : v.state == kDamper ? 1 : 2;
        if (!best) { best = &v; continue; }
        const int bcls = best->state == kReleased ? 0 : best->state == kDamper ? 1 : 2;
        if (cls < bcls || (cls == bcls && v.age < best->age)) best = &v;
    }
    if (best) {
        Cut(*best, false);
        return best;
    }
    return nullptr;
}

/* A note on (0x66FC): every split, sample set and sample it falls in, a voice each, keyed on this tick. */
void NoteOn(int port_index, int ch, int key, int vel, int id) {
    Synth& y = Y();
    Port& port = y.ports[port_index];
    Channel& c = port.ch[ch];
    const Bank& b = port.bank;
    if (!b.ok) return;
    const u8* prog = b.Entry(b.prog, u32(c.prog));
    if (!prog) return;
    const u32 splits = Le32(prog + 0), count = prog[4];
    if (prog[0xC] & 1) Warn("a program's wrap-around pan");
    for (u32 s = 0; s < count; ++s) {
        if (splits + 0x14 * (s + 1) > b.hd.size() - (prog - b.hd.data())) break;
        const u8* split = prog + splits + 0x14 * s;
        if (key < (split[2] & 0x7F) || key > split[4]) continue;
        const u8* sset = b.Entry(b.sset, Le16(split));
        if (!sset || vel < sset[1] || vel > sset[2]) continue;
        for (u32 k = 0; k < sset[3]; ++k) {
            const u8* smpl = b.Entry(b.smpl, Le16(sset + 4 + 2 * k));
            if (!smpl || vel < (smpl[2] & 0x7F) || vel > smpl[4]) continue;
            const u8* vagi = b.Entry(b.vagi, Le16(smpl));
            if (!vagi) {
                Warn("a noise sample");
                continue;
            }
            if (smpl[0x28]) Warn("an LFO");
            for (int f = 0x16; f < 0x20; ++f)
                if (smpl[f] && (f & 1) == 0) { Warn("envelope key-follow"); break; }
            // A sample's exclusive group: the channel's voices of it end (0x70C4).
            if (smpl[0xE])
                for (auto& core : y.voices)
                    for (Voice& v : core)
                        if (v.state == kHeld && v.port == port_index && v.ch == ch && v.smpl[0xE] == smpl[0xE]) {
                            KeyOff(u32(v.core), 1u << v.index);
                            v.state = kReleased;
                        }
            const int prio = smpl[0xF];
            Voice* v = Allocate(smpl, prio);
            if (!v) continue;
            const int core = v->core, index = v->index;
            *v = Voice();
            v->core = core;
            v->index = index;
            v->state = kQueued;
            v->port = port_index;
            v->ch = ch;
            v->key = key;
            v->vel = vel;
            v->id = id;
            v->prio = prio;
            v->prog = prog;
            v->split = split;
            v->sset = sset;
            v->smpl = smpl;
            v->vagi = vagi;
            v->spu_address = b.spu + Le32(vagi);
            v->note_vol = c.next_vol == 0xFF ? 0xFF : c.next_vol * 128 / 127;
            v->note_pan = c.next_pan;
            v->note_bend = c.next_bend;
            v->age = ++y.counter;
            y.queue.push_back(v);
        }
    }
    c.next_vol = c.next_pan = 0xFF;
    c.next_bend = 0xFFFF;
}

/* A note off (0x5DF4): the voices of the key (and id, unless 0xFF; any key
   with bit 7) - sustained under the damper, else released. */
void NoteOff(int port_index, int ch, int key, int id) {
    Synth& y = Y();
    u32 off[2] = {0, 0};
    for (auto& core : y.voices)
        for (Voice& v : core) {
            if (v.port != port_index || v.ch != ch || (v.state != kHeld && v.state != kQueued)) continue;
            if (!(key & 0x80) && v.key != key) continue;
            if (id != 0xFF && v.id != id) continue;
            if (v.state == kQueued) {
                y.queue.erase(std::remove(y.queue.begin(), y.queue.end(), &v), y.queue.end());
                Free(v);
            } else if (y.ports[port_index].ch[ch].damper) {
                v.state = kDamper;
            } else {
                v.state = kReleased;
                off[v.core] |= 1u << v.index;
            }
        }
    for (u32 core = 0; core < 2; ++core)
        if (off[core]) KeyOff(core, off[core]);
}

void AllSoundOffChannel(int port, int ch) {
    for (auto& core : Y().voices)
        for (Voice& v : core)
            if (v.state != kFree && v.port == port && v.ch == ch) {
                if (v.state == kQueued) {
                    auto& q = Y().queue;
                    q.erase(std::remove(q.begin(), q.end(), &v), q.end());
                    Free(v);
                } else {
                    Cut(v, true);
                }
            }
}

/* The voices queued keyed on (0x394C): each its volume, pitch, start, envelope
   and mix, then each core's key-on - written as modhsyn wrote them. */
void KeyOn() {
    Synth& y = Y();
    std::vector<Voice*> waiting;
    // A stolen voice keys on once it has faded (ENVX under 1000); the others
    // core by core, core 0's first, each core's key-on once its voices are set.
    std::vector<Voice*> ready;
    for (Voice* v : y.queue) {
        if (LevelOf(*v) >= 1000) waiting.push_back(v);
        else ready.push_back(v);
    }
    for (u32 core = 0; core < 2; ++core) {
        u32 on = 0;
        for (Voice* v : ready) {
            if (u32(v->core) != core) continue;
            const u32 at = e::Voice(0, core, u32(v->index));
            u32 l, r;
            Volume(*v, &l, &r);
            const u32 p = Pitch(*v);
            if (mixer::Spu2()) {
                sd::SetParam(e::kVolL | at, l);
                sd::SetParam(e::kVolR | at, r);
                sd::SetParam(e::kPitch | at, p);
                sd::SetAddr(e::kSsa | at, v->spu_address);
                sd::SetParam(e::kAdsr1 | at, Le16(v->smpl + 0x12));
                sd::SetParam(e::kAdsr2 | at, Le16(v->smpl + 0x14));
            }
            v->voll = l;
            v->volr = r;
            v->pitch = p;
            const u32 bit = 1u << v->index, flags = v->smpl[0x29];
            v->state = kHeld;
            v->since_kon = 0;
            if (mixer::Native()) {
                mixer::Note note;
                note.sample = SampleAt(y.ports[v->port].bank, Le32(v->vagi));
                note.rate = p / 4096.0;
                note.left = Gain(l);
                note.right = Gain(r);
                note.attack_decay = Le16(v->smpl + 0x12);
                note.sustain_release = Le16(v->smpl + 0x14);
                note.dry_left = (flags & 1) != 0;
                note.dry_right = (flags & 2) != 0;
                note.wet_left = (flags & 4) != 0;
                note.wet_right = (flags & 8) != 0;
                mixer::Main().Start(v->core, v->index, note);
                if (mixer::Spu2()) sound_check::Started(v->core, v->index, v->port, Le32(v->vagi), p, l, r);
            }
            if (!mixer::Spu2()) continue;
            y.noise[core] &= ~bit;
            sd::SetSwitch(e::kNoiseOn | core, y.noise[core]);
            // The dry and reverb sends from the sample's flags (bit 0 L, 1 R, 2 reverb L, 3 reverb R).
            u32& dl = y.dry_l[core];
            u32& dr = y.dry_r[core];
            u32& wl = y.wet_l[core];
            u32& wr = y.wet_r[core];
            dl = (flags & 1) ? dl | bit : dl & ~bit;
            dr = (flags & 2) ? dr | bit : dr & ~bit;
            wl = (flags & 4) ? wl | bit : wl & ~bit;
            wr = (flags & 8) ? wr | bit : wr & ~bit;
            sd::SetSwitch(e::kVmixL | core, dl);
            sd::SetSwitch(e::kVmixR | core, dr);
            sd::SetSwitch(e::kVmixEL | core, wl);
            sd::SetSwitch(e::kVmixER | core, wr);
            on |= bit;
        }
        if (on) sd::SetSwitch(e::kKeyOn | core, on);
    }
    y.queue = waiting;
}

/* Every voice's volume and pitch, written on change; those ended freed (0x4F2C). */
void Update() {
    Synth& y = Y();
    for (auto& core : y.voices)
        for (Voice& v : core) {
            if (v.state == kFree || v.state == kQueued) continue;
            ++v.since_kon;
            const u32 envx = LevelOf(v);
            const bool ended = EndedOf(v);
            if ((v.state == kReleased && envx == 0) || (v.state != kReleased && ended && envx == 0 && v.since_kon > 3)) {
                Free(v);
                continue;
            }
            Write(v);
        }
}

// ---------------------------------------------------------------- messages

void Effect(u32 core) {
    Synth::Effect& f = Y().effect[core];
    SetReverb(core, f.mode, f.depth, f.delay, f.feedback);
    f.mode &= ~0x100u;
}

void Controller(int port_index, int ch, int cc, int value) {
    Synth& y = Y();
    Channel& c = y.ports[port_index].ch[ch];
    switch (cc) {
    case 0: break;                                      // the bank (one a port here)
    case 1: case 2: if (value) Warn("an LFO's depth"); break;
    case 5: case 65: case 84: if (value) Warn("portamento"); break;
    case 6: {                                           // data entry: the reverb's NRPNs
        const u32 core = (c.nrpn_lsb & 0x10) ? 1 : 0;
        if (c.nrpn_msb == 2 && (c.nrpn_lsb == 0 || c.nrpn_lsb == 0x10) && value < 10) {
            y.effect[core].mode = u32(value) | 0x100;
            Effect(core);
        } else if (c.nrpn_msb == 3) {
            switch (c.nrpn_lsb & 15) {
            case 0: y.effect[core].depth = value << 8; break;
            case 1: y.effect[core].depth = -(value << 8); break;
            case 2: y.effect[core].delay = u32(value); break;
            case 3: y.effect[core].feedback = u32(value); break;
            }
            Effect(core);
        }
        break;
    }
    case 7: c.vol = u32(value) * 128 / 127; break;
    case 10: c.pan = std::max(value - 0x40, -0x3F); break;
    case 11: c.expr = u32(value) * 128 / 127; break;
    case 64:
        c.damper = value >= 64;
        if (!c.damper) {
            u32 off[2] = {0, 0};
            for (auto& core : y.voices)
                for (Voice& v : core)
                    if (v.state == kDamper && v.port == port_index && v.ch == ch) {
                        v.state = kReleased;
                        off[v.core] |= 1u << v.index;
                    }
            for (u32 k = 0; k < 2; ++k)
                if (off[k]) KeyOff(k, off[k]);
        }
        break;
    case 98: c.nrpn_lsb = value; break;
    case 99: c.nrpn_msb = value; break;
    case 120: AllSoundOffChannel(port_index, ch); break;
    case 121: c.expr = 128; c.bend = 0; c.damper = false; break;
    case 123: NoteOff(port_index, ch, 0x80, 0xFF); break;
    default: break;
    }
}

/* The voices a one-note message (FD 0/1/2) is for: of the channel, its id
   (0x7F: any) and key (bit 7: any). */
template <class F>
void ForNote(int port_index, int ch, int key, int id, F f) {
    for (auto& core : Y().voices)
        for (Voice& v : core)
            if (v.state != kFree && v.port == port_index && v.ch == ch && (id == 0x7F || v.id == id) &&
                ((key & 0x80) || v.key == key))
                f(v);
}

void Parse(int port_index) {
    Port& port = Y().ports[port_index];
    const std::vector<u8> m = std::move(port.messages);
    port.messages.clear();
    for (std::size_t at = 0; at < m.size();) {
        const u8 status = m[at];
        if (status == 0xF9 && at + 5 <= m.size()) {
            const u8* b = &m[at + 1];
            Channel& c = port.ch[b[1] & 15];
            if (b[0] == 0) c.next_vol = b[2];
            else if (b[0] == 1) c.next_pan = b[2];
            else if (b[0] == 2) c.next_bend = u32(b[2] | b[3] << 7);
            at += 5;
            continue;
        }
        if (status == 0xFD && at + 7 <= m.size()) {
            const u8* b = &m[at + 1];
            const int ch = b[1] & 15, key = (b[1] & 0x10) ? 0x80 : b[2], id = b[3];
            if (b[0] == 0x10) {
                if (b[4]) NoteOn(port_index, ch, b[2] & 0x7F, b[4], id);
                else NoteOff(port_index, ch, key | (b[2] & 0x80), id);
            } else if (b[0] == 0) {
                ForNote(port_index, ch, key, id, [&](Voice& v) { v.note_vol = u32(b[4]) * 128 / 127; });
            } else if (b[0] == 1) {
                ForNote(port_index, ch, key, id, [&](Voice& v) { v.note_pan = b[4]; });
            } else if (b[0] == 2) {
                ForNote(port_index, ch, key, id, [&](Voice& v) { v.note_bend = u32(b[4] | b[5] << 7); });
            }
            at += 7;
            continue;
        }
        if (status < 0x80 || at + 1 > m.size()) { ++at; continue; }
        const int kind = status & 0xF0, ch = status & 15;
        const int size = (kind == 0xC0 || kind == 0xD0) ? 2 : 3;
        if (at + std::size_t(size) > m.size()) break;
        const int d1 = m[at + 1], d2 = size == 3 ? m[at + 2] : 0;
        Channel& c = port.ch[ch];
        switch (kind) {
        case 0x90:
            if (d2) NoteOn(port_index, ch, d1, d2, 0xFF);
            else NoteOff(port_index, ch, d1, 0xFF);
            break;
        case 0x80: NoteOff(port_index, ch, d1, 0xFF); break;
        case 0xB0: Controller(port_index, ch, d1, d2); break;
        case 0xC0: c.prog = d1; break;
        case 0xE0: c.bend = (d1 | d2 << 7) - 0x2000; break;
        default: break;
        }
        at += std::size_t(size);
    }
}

}  // namespace

void Init() {
    Synth& y = Y();
    y = Synth();
    for (int core = 0; core < 2; ++core) {
        for (int i = 0; i < 24; ++i) {
            y.voices[core][i].core = core;
            y.voices[core][i].index = i;
        }
        for (int i = 23; i >= 0; --i) y.free[core].push_back(i);
    }
}

void SetReverb(u32 core, u32 mode, s32 depth, u32 delay, u32 feedback) {
    if (mixer::Spu2()) sd::SetEffectAttr(core, mode, depth, depth, delay, feedback);
    if (!mixer::Native()) return;
    // (The depth as EVOL takes it: 0x3FFF full, no sign.)
    const float gain = (depth & 0x8000) ? 1.0f : float(s16(u32(depth) << 1)) / 32768.0f;
    mixer::Main().SetReverb(int(core & 1), int(mode & 0xFF), gain, gain, int(delay), int(feedback), (mode & 0x100) != 0);
    // On the console both cores' reverbs use the same memory (this driver puts both at its end): two at once would mix.
    if ((core & 1) == 0 && (mode & 0xFF) != 0) Warn("a reverb on core 0, whose memory the console shared with core 1's");
}

bool Load(int port, u32 spu_address, const std::vector<u8>& hd, const std::vector<u8>& bd) {
    if (port < 0 || port >= kPorts) return false;
    Bank b;
    b.hd = hd;
    if (mixer::Native()) b.bd = std::make_shared<const std::vector<u8>>(bd);
    b.spu = spu_address;
    // "IECSsreV" (SCEIVers), then "IECSdaeH" (SCEIHead) at 0x10: its chunk
    // size, the HD's size, the BD's, then the Prog, Sset, Smpl, Vagi chunks.
    if (hd.size() < 0x40 || std::memcmp(hd.data(), "IECSsreV", 8) != 0) return false;
    const u32 head = 0x10;
    if (std::memcmp(&hd[head], "IECSdaeH", 8) != 0) return false;
    // (after the tag: the chunk's size, the HD's, the BD's, then the chunks)
    b.prog = Le32(&hd[head + 0x14]);
    b.sset = Le32(&hd[head + 0x18]);
    b.smpl = Le32(&hd[head + 0x1C]);
    b.vagi = Le32(&hd[head + 0x20]);
    b.ok = b.prog < hd.size() && b.sset < hd.size() && b.smpl < hd.size() && b.vagi < hd.size();
    Y().ports[port].bank = std::move(b);
    return Y().ports[port].bank.ok;
}

void ShortMessage(int port, u32 message) {
    if (port < 0 || port >= kPorts) return;
    const u8 status = u8(message);
    const int size = ((status & 0xF0) == 0xC0 || (status & 0xF0) == 0xD0) ? 2 : 3;
    for (int i = 0; i < size; ++i) Y().ports[port].messages.push_back(u8(message >> (8 * i)));
}

void SpecialMessage(int port, const u8* bytes) {
    if (port < 0 || port >= kPorts) return;
    const int size = bytes[0] == 0xF9 ? 5 : bytes[0] == 0xFD ? 7 : 0;
    Y().ports[port].messages.insert(Y().ports[port].messages.end(), bytes, bytes + size);
}

void Tick() {
    for (int port = 0; port < kPorts; ++port) Parse(port);
    KeyOn();
    Update();
}

void SetVolume(int port, u32 volume) {
    if (port >= 0 && port < kPorts) Y().ports[port].volume = volume;
}

void AllNotesOff(int port) {
    for (int ch = 0; ch < 16; ++ch) NoteOff(port, ch, 0x80, 0xFF);
}

void AllSoundOff(int port) {
    for (int ch = 0; ch < 16; ++ch) AllSoundOffChannel(port, ch);
}

void ChannelState(int port, u8 out[16]) {
    std::memset(out, 0, 16);
    for (auto& core : Y().voices)
        for (Voice& v : core) {
            if (v.port != port || v.state == kFree) continue;
            out[v.ch] |= (v.state == kHeld || v.state == kQueued) ? 1 : v.state == kDamper ? 2 : 4;
        }
}

void SetOutputMode(int stereo) { Y().mono = stereo == 0; }

void CopyPart(int from, int to) {
    const int back = mixer::PartInUse();
    mixer::UsePart(from);
    const mixer::Mixer& theirs = mixer::Main();
    const Synth& of = Y();
    mixer::UsePart(to);
    mixer::Main().SetUpAs(theirs);
    Init();
    Synth& y = Y();
    y.mono = of.mono;
    for (int core = 0; core < 2; ++core) y.effect[core] = of.effect[core];
    for (int port = 0; port < kPorts; ++port) {
        y.ports[port] = of.ports[port];
        y.ports[port].messages.clear();                 // (what was asked for sounds there)
    }
    mixer::UsePart(back);
}
void CopyPort(int from, int to, int port) {
    if (port < 0 || port >= kPorts) return;
    const int back = mixer::PartInUse();
    mixer::UsePart(to);
    AllSoundOff(port);
    Y().ports[port] = Of(from)->ports[port];
    Y().ports[port].messages.clear();
    mixer::UsePart(back);
}
void SwapParts(int a, int b) {
    Of(a), Of(b);
    std::swap(Of(a), Of(b));
    mixer::SwapParts(a, b);
}

}  // namespace ps2host::hsyn
