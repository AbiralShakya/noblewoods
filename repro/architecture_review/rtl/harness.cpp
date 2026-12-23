// Runs one matrix product (or a group of expert products) through array_top and checks every sum.
//
// usage: sim M K blocks_per_expert experts P VS interleave bus_bytes hbm_latency refresh(0 none, 1 together, 2 apart) ports_per_column jitter [drop]
// Prints one line of JSON. "drop" removes the hazard distance on purpose: the check must then fail.
#include "Varray_top.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>
#include <map>
#ifndef R_
#define R_ 64
#define C_ 64
#define LR_ 8
#define RING_ 64
#endif
static const int R = R_, C = C_, LR = LR_, G = R / LR, RING = RING_, PARTS = LR * C / 256;
static std::vector<int8_t> noise(1 << 22);
static inline int8_t W(int e, int n0, long k, int c) { return noise[(e * 1000003L + (n0 * C + c) * 4099L + k * 7L) & ((1 << 22) - 1)]; }
static inline int8_t X(int e, int m, long k) { return noise[(e * 700001L + m * 9973L + k * 13L + 12345) & ((1 << 22) - 1)]; }
struct Tile { bool real, first; int e, block, fold, slot; };
struct Stripe { long entry; int part; double at; };

int main(int argc, char** argv) {
  auto arg = [&](int i, double d) { return argc > i ? atof(argv[i]) : d; };
  int M = arg(1, 16), K = arg(2, 2048), nb = arg(3, 16), ne = arg(4, 1), P = arg(5, 32), VS = arg(6, 2), inter = arg(7, 16);
  double bus = arg(8, 849), lat = arg(9, 17); int refresh = arg(10, 1), A = arg(11, 1); double jitter = arg(12, 1); bool drop = argc > 13;
  std::mt19937 gen(7);
  for (auto& x : noise) x = (int)(gen() % 255) - 127;
  int folds = K / R, need = drop ? 1 : (R + 2 + P - 1) / P;
  std::vector<Tile> prog; std::vector<std::pair<int, int>> blocks;
  for (int e = 0; e < ne; e++) for (int b = 0; b < nb; b++) blocks.push_back({e, b});
  // batches of `inter` output blocks take turns; a batch shorter than the hazard distance is padded with idle tiles
  int bubbles = 0; size_t i0 = 0; long total = blocks.size(); int nbatch = std::max(1L, total / inter);
  for (int q = 0; q < nbatch; q++) {
    int size = total / nbatch + (q < total % nbatch);
    for (int f = 0; f < folds; f++) {
      for (int j = 0; j < size; j++) prog.push_back({true, f == 0, blocks[i0 + j].first, blocks[i0 + j].second, f, j});
      for (int j = size; j < need; j++) { prog.push_back({false, false, 0, 0, 0, 0}); bubbles++; }
    }
    i0 += size;
  }
  int slots = 0; for (auto& t : prog) slots = std::max(slots, t.slot + 1);
  int program = prog.size();
  // the last sums leave through the read slots of idle tiles
  for (int j = 0; j < slots; j++) prog.push_back({false, true, 0, 0, 0, j});
  int tiles = prog.size();
  // what each first tile drains: the block that held the slot before
  std::map<int, Tile> holder; std::vector<int> drains; std::vector<Tile> drained; std::vector<char> known;
  for (auto& t : prog) { if (t.first) { known.push_back(holder.count(t.slot)); drained.push_back(known.back() ? holder[t.slot] : t); } if (t.real) holder[t.slot] = t; }
  // groups in the order the loader uses them
  std::vector<std::pair<int, int>> order;
  for (long t = 0; t < (long)(tiles + 1) * P + R; t++) for (int g = 0; g < G; g++) {
    long d = t - g * (LR + 1L); if (d >= 0 && d % P == 0 && d / P < tiles && prog[d / P].real) order.push_back({(int)(d / P), g}); }

  auto* top = new Varray_top; top->rst = 1; top->clk = 0; top->tiles = tiles; top->P = P; top->VS = VS; top->M = M; for (int q = 0; q < 8; q++) top->stripe_valid[q] = 0;
  std::vector<double> chan(16, 0.0), phase(16, 0.0);
  std::uniform_real_distribution<double> uni(0, 1); std::exponential_distribution<double> ex(1.0);
  const double TREFI = 3900 / 6.0249, TRFC = 490 / 6.0249;           // array clocks of 3.138 ns x 1.92; twelve 32 Gb dice (vlsr/hbm_accuracy.py)
  for (auto& p : phase) p = refresh == 2 ? uni(gen) * TREFI : 0.5 * TREFI;
  std::deque<Stripe> flight; long asked = 0, sent = 0; double busfree = 0; long bad = 0, seen = 0; long now = 0;
  std::vector<long> seq(C, 0); std::vector<int> vec(C, 0);
  std::map<long, std::vector<int32_t>> gold;
  auto want = [&](const Tile& t) { long id = t.e * 100003L + t.block; auto it = gold.find(id); if (it != gold.end()) return id;
    std::vector<int32_t> z(M * C, 0);
    for (int m = 0; m < M; m++) for (long k = 0; k < K; k++) { int x = X(t.e, m, k); for (int c = 0; c < C; c++) z[m * C + c] += x * W(t.e, t.block, k, c); }
    gold[id] = z; if (gold.size() > 600) gold.erase(gold.begin()); if (!gold.count(id)) gold[id] = z; return id; };
  int ak = 0, am = 0; bool have = false; long first_load = -1;
  auto half = [&](int c) { top->clk = c; top->eval(); };
  for (int i = 0; i < 4; i++) { half(1); half(0); }
  top->rst = 0; top->eval();
  long limit = (long)(tiles + 4) * P * 40 + 100000;
  while (now < limit) {
    for (int z = 0; z < 2; z++) {
      int k = top->prog_k; const Tile& t = prog[std::min(k, tiles - 1)];
      top->prog_real = t.real; top->prog_first = t.first; top->prog_slot = t.slot;
      top->load_real = prog[std::min((int)top->load_k, tiles - 1)].real; top->eval();
    }
    if (!top->running) break;
    // requests: as many groups as the ring has room for
    while (asked < (long)order.size() && asked < (long)top->head + RING) {
      for (int p = 0; p < PARTS; p++) {
        int ch = sent++ % 16; double t = std::max(chan[ch], (double)now);
        double in = fmod(t - phase[ch] + 10 * TREFI, TREFI); if (refresh && in < TRFC) t += TRFC - in;
        t += 256 / (193.0 * 0.778) + jitter * ex(gen); chan[ch] = t;
        flight.push_back({asked, p, t + lat});
      }
      asked++;
    }
    // the bus brings whole stripes at its own rate, earliest first
    for (int q = 0; q < 8; q++) {
      top->stripe_valid[q] = 0;
      if (busfree > now) continue;
      int best = -1; for (int i = 0; i < (int)flight.size(); i++) if (flight[i].at <= now && (best < 0 || flight[i].at < flight[best].at)) best = i;
      if (best >= 0) {
        Stripe s = flight[best]; flight.erase(flight.begin() + best); busfree = std::max(busfree, (double)now - 1) + 256 / bus;
        auto [k, g] = order[s.entry]; const Tile& t = prog[k];
        for (int x = 0; x < 256; x++) { int at = s.part * 256 + x; top->stripe[q][x] = W(t.e, t.block, (long)t.fold * R + g * LR + at / C, at % C); }
        top->stripe_valid[q] = 1; top->stripe_entry[q] = s.entry % RING; top->stripe_part[q] = s.part;
      }
    }
    top->eval();
    bool ask = top->act_ask; int nk = top->act_k, nm = top->act_m;
    half(1);
    if (ask) { const Tile& t = prog[nk]; for (int r = 0; r < R; r++) top->act[r] = t.real ? X(t.e, nm, (long)t.fold * R + r) : 0; }
    half(0);
    now++;
    for (int c = 0; c < C; c++) if (top->drain_valid[c]) {
      long q = seq[c]; int m = vec[c]; if (++vec[c] == M) { vec[c] = 0; seq[c]++; }
      if (!known[q]) continue;
      long id = want(drained[q]); seen++; if (gold[id][m * C + c] != (int32_t)top->drain[c]) bad++;
    }
  }
  printf("{\"rows\": %d, \"columns\": %d, \"rows_per_clock\": %d, \"tokens\": %d, \"spacing\": %d, \"tiles\": %d, \"bubbles\": %d, \"clocks\": %d, \"stalls\": %d, \"flush\": %d, "
         "\"checked\": %ld, \"expected\": %ld, \"wrong\": %ld, \"bus_clash\": %d, \"port_clash\": %d, \"slots\": %d}\n", R, C, LR, M, P, program, bubbles, (int)top->clocks, (int)top->stalls,
         (tiles - program) * P, seen, total * M * C, bad, (int)top->bus_clash, (int)top->port_clash, slots);
  return 0;
}
