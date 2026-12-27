// Tiles that wait for their weights, behind Ramulator 2.1's HBM4 controllers and a finite buffer. Built and called by run.py.
//
// stdin: Ramulator's configuration of one channel (JSON, one line), then one line a run:
//   name channels ticks_per_clock transit_ticks buffer_bytes bus_bytes_per_clock arrays group_bytes groups tile_clocks tiles tokens_wait refresh_phases bank_hash stream...
// stream: "dense BASE" (tiles of all arrays side by side in one object) or "experts SKEW N BASE..." (each array takes the next object when it has finished one;
//   an object holds ``tiles`` tiles in the order they are used, and array a starts SKEW x a tiles into it). BASE is a stripe number (256 bytes). tokens_wait is "blocks clocks": a tile may not start before
//   ``clocks`` clocks have passed since the tile ``blocks`` before it (the sum it adds to must be back). 0 0: no such rule.
// Address map: stripe s -> pseudochannel s mod (2 channels), then 1 KiB pages: bank group, stack ID, bank, row (the map of physical/ramulator/hbm4_sweep.py, "page").
// bank_hash 1: the bank is XORed with the low three bits of the row, a common controller option.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "ramulator/base/config.h"
#include "ramulator/base/factory.h"
#include "ramulator/base/request.h"
#include "ramulator/frontend/i_frontend.h"
#include "ramulator/memory_system/i_memory_system.h"

using namespace Ramulator;
constexpr int STRIPE = 256, BURST = 32, SIDS = 3, GROUPS = 2, BANKS = 8, PAGE = 32;

struct Channel {
  std::unique_ptr<IFrontEnd> front;
  std::unique_ptr<IMemorySystem> memory;
  std::vector<std::pair<int64_t, int64_t>> todo;      // (stripe, chunk), in the order the tiles use them
  size_t next = 0;
  int burst = 0;
  int64_t now = 0;
};

static AddrVec_t place(int64_t stripe, int burst, int pseudo, bool hash) {
  int64_t b = stripe / pseudo * (STRIPE / BURST) + burst, page = b / PAGE, rest = page / GROUPS;
  int group = page % GROUPS, sid = rest % SIDS;
  rest /= SIDS;
  int64_t row = rest / BANKS;
  return {0, int(stripe % pseudo % 2), sid, group, int(hash ? (rest ^ row) % BANKS : rest % BANKS), int(row % (1 << 14)), int(b % PAGE)};
}

int main() {
  std::string line;
  std::getline(std::cin, line);
  ConfigNode config = Config::parse_config_string(line);
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string name, kind;
    int channels, arrays, groups, blocks, back, phases, hash;
    int64_t transit, buffer, group_bytes, tiles;
    double per_clock, bus, tile_clocks;
    in >> name >> channels >> per_clock >> transit >> buffer >> bus >> arrays >> group_bytes >> groups >> tile_clocks >> tiles >> blocks >> back >> phases >> hash >> kind;
    const int pseudo = 2 * channels;
    // The stream. A chunk is what all arrays load in one step: ``group_bytes`` each. Chunk c belongs to round c / groups.
    std::vector<int64_t> base;
    int64_t objects = 1, b;
    int skew = 0;
    if (kind == "experts") in >> skew >> objects;
    for (int64_t i = 0; i < objects && in >> b; i++) base.push_back(b);
    const int64_t rounds = kind == "dense" ? tiles / arrays : (objects + arrays - 1) / arrays * tiles;
    const int64_t chunks = rounds * groups;
    std::vector<Channel> ch(channels);
    std::vector<int64_t> left(chunks, 0), chunk_end(chunks, 0), ready(chunks, 0);
    int64_t sent = 0;
    for (int64_t c = 0; c < chunks; c++) {
      for (int a = 0; a < arrays; a++) {
        int64_t round = c / groups, g = c % groups, first;
        if (kind == "dense") first = base[0] * STRIPE + (c * arrays + a) * group_bytes;                       // a round's groups side by side: eight arrays read one run
        else {
          int64_t o = round / tiles * arrays + a;
          if (o >= objects) continue;
          first = base[o] * STRIPE + ((round + a * skew) % tiles * groups + g) * group_bytes;
        }
        for (int64_t at = first; at < first + group_bytes; at += STRIPE) {
          int64_t s = at / STRIPE;
          ch[s % pseudo / 2].todo.push_back({s, c});
          left[c] += STRIPE / BURST;
          sent += STRIPE;
        }
      }
      chunk_end[c] = sent;
    }
    for (int i = 0; i < channels; i++) {
      ConfigNode copy = config;
      ch[i].front.reset(Factory::create_frontend(copy));
      ch[i].memory.reset(Factory::create_memory_system(copy));
      ch[i].front->connect_memory_system(ch[i].memory.get());
      ch[i].memory->connect_frontend(ch[i].front.get());
      if (phases > 1) for (int64_t k = 0, n = int64_t(i % phases) * 15600 / phases; k < n; k++) ch[i].memory->tick();   // 3.9 us of quarter-nanosecond ticks
    }
    // Time in array clocks. In each: the loader takes a chunk if it is due, there and the bus has carried it; then the channels run to the next clock.
    const double step = tile_clocks / groups;
    double due = 0, bus_free = 0;
    int64_t taken = 0, clock = 0, waited = 0;
    std::vector<int64_t> starts(rounds, 0);
    for (; taken < chunks; clock++) {
      const int64_t now = int64_t(clock * per_clock);
      if (clock >= due) {
        int64_t round = taken / groups;
        bool first = taken % groups == 0, sums = !first || !blocks || round < blocks || clock - starts[round - blocks] >= back;
        if (sums && !left[taken] && ready[taken] + transit <= now) {
          if (bus_free <= clock + 1e-9 || bus <= 0) {
            if (first) starts[round] = clock;
            if (bus > 0) bus_free = std::max(bus_free, double(clock) - 1) + (chunk_end[taken] - (taken ? chunk_end[taken - 1] : 0)) / bus;
            taken++;
            due = clock < due + 1 ? due + step : clock + step;
          }
        } else if (sums) waited++;
      }
      const int64_t used = taken ? chunk_end[taken - 1] : 0, end = int64_t((clock + 1) * per_clock);
      for (auto& c : ch) {
        for (int64_t t = now; t < end; t++) {
          while (c.next < c.todo.size()) {
            auto [s, k] = c.todo[c.next];
            if (chunk_end[k] > used + buffer) break;       // no place in the buffer for this chunk yet
            Request r(place(s, c.burst, pseudo, hash), Request::Type::Read);
            r.addr = s * STRIPE + c.burst * BURST;
            r.size_bytes = BURST;
            r.source_id = 0;
            int64_t* l = &left[k];
            int64_t* at = &ready[k];
            const int64_t* clk = &c.now;
            r.callback = [l, at, clk](Request&) { --*l; *at = std::max(*at, *clk); };
            if (!c.memory->send(r)) break;
            if (++c.burst == STRIPE / BURST) c.burst = 0, c.next++;
          }
          c.now = t;
          c.memory->tick();
        }
      }
      if (clock > 40000000) { std::cerr << name << ": no end\n"; return 1; }
    }
    std::printf("{\"name\": \"%s\", \"clocks\": %lld, \"chunks\": %lld, \"rounds\": %lld, \"bytes\": %lld, \"clocks_without_weights\": %lld, \"ideal_clocks\": %.1f}\n", name.c_str(), (long long)clock,
                (long long)chunks, (long long)rounds, (long long)sent, (long long)waited, rounds * tile_clocks);
    std::fflush(stdout);
  }
}
