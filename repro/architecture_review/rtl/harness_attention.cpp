// Attention on one array: the value product P V of one head, with the score product Q K^T of the next head filling the clocks it has to wait.
//
// usage: sim waves sums_a_block heads_in_flight scores(0|1) [ignore]
//   sums_a_block      folds of an output block take turns over this many separate sums, added at the end by the closing adder
//   heads_in_flight   how many heads' value products may take turns
//   scores            whether score tiles may fill in
//   ignore            forget the read-back distance: the check must then fail
// Integers stand for the numbers, so every sum has one right value; HOP gives the timing. Prints one line of JSON.
#include "Varray_top.h"
#include "verilated.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <vector>
static const int R = R_, C = C_, LR = LR_, G = R / LR, RING = RING_, PARTS = LR * C / 256, HOP = HOP_, A = A_;
static const int KEYS = 4096, HEAD = 128, M = 4, P = 8, VS = 1;       // 4 queries share a key-value head; 8 clocks load a tile
static std::vector<int8_t> noise(1 << 22);
static inline int8_t W(int e, int n0, long k, int c) { return noise[(e * 1000003L + (n0 * C + c) * 4099L + k * 7L) & ((1 << 22) - 1)]; }
static inline int8_t X(int e, int m, long k) { return noise[(e * 700001L + m * 9973L + k * 13L + 12345) & ((1 << 22) - 1)]; }
struct Tile { bool real, first; int op, block, fold, slot, acc; bool af, al; int fop, fblock; };
struct Block { int op, id, folds, next = 0, chains, drained = 0, acc = -1; std::vector<int> slot; std::vector<long> last; };

int main(int argc, char** argv) {
  int waves = atoi(argv[1]), S = atoi(argv[2]), heads = atoi(argv[3]); bool scores = atoi(argv[4]), ignore = argc > 5;
  std::mt19937 gen(7); for (auto& x : noise) x = (int)(gen() % 255) - 127;
  const long D = ignore ? 1 : (HOP * R + 2 + P - 1) / P;               // tiles from a write to the next read of the same sum
  const int pvf = KEYS / R, pvb = HEAD / C, qkf = HEAD / R, qkb = KEYS / C;
  // ---- the program: a value tile if one is ready, else a score tile, else an idle one
  std::vector<Block> all; std::vector<std::vector<int>> pv(waves), qk(waves + 1);
  for (int w = 0; w < waves; w++) {
    for (int b = 0; b < pvb; b++) { pv[w].push_back(all.size()); all.push_back({2 * w, b, pvf, 0, std::min(S, pvf)}); }
    if (scores) for (int b = 0; b < qkb; b++) { qk[w].push_back(all.size()); all.push_back({2 * w + 1, b, qkf, 0, 1}); } }
  struct Slot { long ready = -1; int block = -1; };                    // block: whose finished sum is still in it
  std::vector<Slot> slots; std::vector<Tile> prog; long pvt = 0, idle = 0; int accs = 0; std::deque<int> freeacc;
  auto take = [&](long k) {                                            // a sum's place: one with a finished sum to read out, else an unused one
    int best = -1; for (int i = 0; i < (int)slots.size(); i++) if (slots[i].ready >= 0 && slots[i].ready <= k && (best < 0 || slots[i].ready < slots[best].ready)) best = i;
    if (best < 0) { best = slots.size(); slots.push_back({}); }
    return best; };
  auto readout = [&](Tile& t, int s) {                                 // what a first tile's read slot brings out
    int b = slots[s].block; t.acc = 0; t.af = t.al = false; t.fblock = -1;
    if (b >= 0) { Block& B = all[b];
      if (B.acc < 0) { if (freeacc.empty()) freeacc.push_back(accs++); B.acc = freeacc.front(); freeacc.pop_front(); }
      t.acc = B.acc; t.af = B.drained == 0; t.al = ++B.drained == B.chains; t.fop = B.op; t.fblock = B.id; if (t.al) freeacc.push_back(B.acc); }
    slots[s].block = -1; };
  auto issue = [&](int b, long k) {                                    // next fold of block b on a sum that is ready, or false
    Block& B = all[b]; if (B.next == B.folds) return false;
    int j = -1; if ((int)B.slot.size() < B.chains) j = B.slot.size(); else for (int c = 0; c < B.chains; c++) if (B.last[c] + D <= k && (j < 0 || B.last[c] < B.last[j])) j = c;
    if (j < 0) return false;
    Tile t{true, j == (int)B.slot.size(), B.op, B.id, B.next, 0};
    if (t.first) { int s = take(k); readout(t, s); B.slot.push_back(s); B.last.push_back(k); slots[s].ready = -1; } else { t.acc = 0; t.af = t.al = false; t.fblock = -1; }
    t.slot = B.slot[j]; B.last[j] = k; B.next++; prog.push_back(t);
    if (B.next == B.folds) for (int c = 0; c < B.chains; c++) { slots[B.slot[c]].ready = B.last[c] + D; slots[B.slot[c]].block = b; }
    return true; };
  auto done = [&](std::vector<int>& v) { for (int b : v) if (all[b].next < all[b].folds) return false; return true; };
  int w = 0;
  while (true) {
    while (w < waves && done(pv[w]) ) w++;
    long k = prog.size(); bool ok = false; int wq = 0; while (wq < waves && done(qk[wq])) wq++;
    if (w == waves && wq >= waves) break;
    for (int h = w; h < std::min(waves, w + heads) && !ok; h++) {
      if (scores && wq <= h) break;                                    // a head's values wait for its scores
      auto v = pv[h]; std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return all[a].next < all[b].next; });
      for (int b : v) if ((ok = issue(b, k))) { pvt++; break; } }
    if (!ok && wq < waves && wq <= w + heads) for (int b : qk[wq]) if ((ok = issue(b, k))) break;
    if (!ok) { prog.push_back({false, false, 0, 0, 0, 0, 0, false, false, 0, -1}); idle++; }
  }
  const long program = prog.size();
  for (bool left = true; left;) { left = false; long k = prog.size(); Tile t{false, true, 0, 0, 0, 0, 0, false, false, 0, -1};   // read the last sums out
    int s = -1; for (int i = 0; i < (int)slots.size(); i++) if (slots[i].block >= 0) { left = true; if (slots[i].ready <= k && s < 0) s = i; }
    if (!left) break; if (s < 0) { t.first = false; } else { t.slot = s; readout(t, s); } prog.push_back(t); }
  const int tiles = prog.size(); std::vector<std::pair<int, int>> finals; for (auto& t : prog) if (t.first && t.al) finals.push_back({t.fop, t.fblock});
  std::vector<std::pair<int, int>> order;
  for (long t = 0; t < (long)(tiles + 1) * P + G * (HOP * LR + 1); t++) for (int g = 0; g < G; g++) { long d = t - g * (HOP * LR + 1L); if (d >= 0 && d % P == 0 && d / P < tiles && prog[d / P].real) order.push_back({(int)(d / P), g}); }

  auto* top = new Varray_top; top->rst = 1; top->clk = 0; top->tiles = tiles; top->P = P; top->VS = VS; top->M = M;
  for (int q = 0; q < 8; q++) top->stripe_valid[q] = 0;
  auto half = [&](int c) { top->clk = c; top->eval(); };
  for (int i = 0; i < 4; i++) { half(1); half(0); } top->rst = 0; top->eval();
  std::map<std::pair<int, int>, std::vector<int32_t>> gold; long bad = 0, seen = 0, now = 0, sent = 0, badv = 0;
  auto want = [&](std::pair<int, int> id) -> std::vector<int32_t>& { auto it = gold.find(id); if (it != gold.end()) return it->second;
    auto& z = gold[id]; z.assign(M * C, 0); long K = id.first % 2 ? HEAD : KEYS;
    for (int m = 0; m < M; m++) for (long k = 0; k < K; k++) { int x = X(id.first, m, k); for (int c = 0; c < C; c++) z[m * C + c] += x * W(id.first, id.second, k, c); } return z; };
  std::vector<long> seq(C, 0); std::vector<int> vec(C, 0);
  while (now < (long)(tiles + 60) * P * 4 + 20000) {
    for (int z = 0; z < 2; z++) { const Tile& t = prog[std::min((int)top->prog_k, tiles - 1)];
      top->prog_real = t.real; top->prog_first = t.first; top->prog_slot = t.slot; top->prog_acc = t.acc; top->prog_acc_first = t.af; top->prog_acc_last = t.al;
      top->load_real = prog[std::min((int)top->load_k, tiles - 1)].real; top->eval(); }
    if (!top->running) break;
    for (int q = 0; q < 8; q++) { top->stripe_valid[q] = 0;              // weights always in time: this run is about the sums
      long e = sent / PARTS; int p = sent % PARTS; if (e >= (long)order.size() || e >= (long)top->head + RING) continue;
      auto [k, g] = order[e]; const Tile& t = prog[k];
      for (int x = 0; x < 256; x++) { int at = p * 256 + x; top->stripe[q][x] = W(t.op, t.block, (long)t.fold * R + g * LR + at / C, at % C); }
      top->stripe_valid[q] = 1; top->stripe_entry[q] = e % RING; top->stripe_part[q] = p; sent++; }
    top->eval(); bool ask = top->act_ask; int nk = top->act_k, nm = top->act_m;
    half(1); if (ask) { const Tile& t = prog[nk]; for (int r = 0; r < R; r++) top->act[r] = t.real ? X(t.op, nm, (long)t.fold * R + r) : 0; } half(0); now++;
    for (int c = 0; c < C; c++) if (top->final_valid[c]) { long q = seq[c]; int m = vec[c]; if (++vec[c] == M) { vec[c] = 0; seq[c]++; }
      seen++; if (want(finals[q])[m * C + c] != (int32_t)top->final_sum[c]) { bad++; if (finals[q].first % 2 == 0) badv++; } }
  }
  printf("{\"rows\": %d, \"columns\": %d, \"hop\": %d, \"waves\": %d, \"sums\": %d, \"heads\": %d, \"scores\": %d, \"distance\": %ld, \"tiles\": %ld, \"idle\": %ld, \"clocks\": %d, \"stalls\": %d, \"readout_clocks\": %ld, "
         "\"checked\": %ld, \"expected\": %ld, \"wrong\": %ld, \"wrong_values\": %ld, \"bus_clash\": %d, \"port_clash\": %d, \"places\": %d, \"running_sums\": %d}\n", R, C, HOP, waves, S, heads, scores, D * P, program, idle, (int)top->clocks,
         (int)top->stalls, (tiles - program) * P, seen, (long)finals.size() * M * C, bad, badv, (int)top->bus_clash, (int)top->port_clash, (int)slots.size(), accs * M);
  return 0;
}
