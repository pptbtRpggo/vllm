// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// CPU-only counterpart to pp_closed_loop.simulate for the TTFT profile clock.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace {
struct Batch {
  double ready;
  std::vector<int> sampled;
};

// Column order is shared with ttft_shape_replay.FEATURES.
enum Feature {
  Bias,
  Requests,
  PrefillRequests,
  DecodeRequests,
  PrefillTokens,
  DecodeTokens,
  DecodeContext,
  PrefillContext,
  CausalPairs,
  MaxQuery,
  MaxContext,
  Mixed,
  DecodeOnly,
  NumFeatures
};
}  // namespace

extern "C" int simulate_split_with_sender(int n, const int* prompts, const int* outputs,
                              int concurrency, int stages, const int* layers,
                              int budget, int slots, int chunk,
                              const double* host, const double* weights,
                              const double* fixed, const double* links,
                              const double* sender,
                              double* ttft) {
  std::vector<int> consumed(n), generated(n), running;
  std::vector<double> sent(n), arrivals(n), resource_free(2 * stages - 1);
  std::deque<int> waiting;
  std::deque<Batch> pipeline;
  int issued = 0, arrived = 0, complete = 0, active = 0;
  double now = 0, dispatch_ready = 0, admit_ready = 0;
  auto issue = [&](double start) {
    sent[issued] = start;
    arrivals[issued] = std::max(start + host[0], admit_ready);
    admit_ready = arrivals[issued++] + host[1];
  };
  for (int i = 0; i < std::min(concurrency, n); ++i) issue(0);

  while (complete < n) {
    while (!pipeline.empty() && pipeline.front().ready <= now) {
      for (int i : pipeline.front().sampled) {
        const double visible = now + host[3];
        if (++generated[i] == 1) ttft[i] = visible - sent[i];
        if (generated[i] == outputs[i]) {
          --active;
          ++complete;
          if (issued < n) issue(visible);
        } else {
          running.push_back(i);
        }
      }
      pipeline.pop_front();
    }
    while (arrived < issued && arrivals[arrived] <= now) {
      waiting.push_back(arrived++);
    }
    if (complete == n) break;
    const bool eligible =
        !running.empty() || (!waiting.empty() && active < slots);
    const bool slot = pipeline.size() < static_cast<size_t>(stages);
    if (eligible && slot && now >= dispatch_ready) {
      // FCFS with monotone inbox arrivals: issuance order is admission order.
      std::sort(running.begin(), running.end(), std::greater<int>());
      int remaining = budget;
      std::vector<int> sampled, partial;
      std::array<double, NumFeatures> x{};
      x[Bias] = 1;
      while (remaining &&
             (!running.empty() || (!waiting.empty() && active < slots))) {
        int i;
        if (!running.empty()) {
          i = running.back();
          running.pop_back();
        } else {
          i = waiting.front();
          waiting.pop_front();
          ++active;
        }
        const int ctx = consumed[i];
        int prompt = std::min(remaining, std::max(0, prompts[i] - ctx));
        if (chunk) prompt = std::min(prompt, chunk);
        const int query = prompt ? prompt : 1;
        remaining -= query;
        ++x[Requests];
        ++x[prompt ? PrefillRequests : DecodeRequests];
        x[prompt ? PrefillTokens : DecodeTokens] += query;
        x[prompt ? PrefillContext : DecodeContext] += ctx;
        x[CausalPairs] +=
            double(query) * ctx + double(query) * (query + 1.) / 2.;
        x[MaxQuery] = std::max(x[MaxQuery], double(query));
        x[MaxContext] = std::max(x[MaxContext], double(ctx));
        consumed[i] += query;
        (consumed[i] < prompts[i] ? partial : sampled).push_back(i);
      }
      running.insert(running.end(), partial.begin(), partial.end());
      const int phase =
          x[PrefillTokens] == 0 ? 2 : (x[DecodeTokens] == 0 ? 0 : 1);
      if (!std::isfinite(fixed[phase * stages])) return 10 + phase;
      x[Mixed] = phase == 1;
      x[DecodeOnly] = phase == 2;
      double end = now;
      for (int rank = 0; rank < stages; ++rank) {
        double layer_ms = 0;
        for (int col = 0; col < NumFeatures; ++col) {
          layer_ms += weights[rank * NumFeatures + col] * x[col];
        }
        const double compute = fixed[phase * stages + rank] +
                               layers[rank] * std::max(0.01, layer_ms);
        double& stage = resource_free[2 * rank];
        end = stage = std::max(end, stage) + compute;
        if (rank + 1 < stages) {
          const double* link = links + 2 * (phase * (stages - 1) + rank);
          const double handoff = link[0] + link[1] * (budget - remaining);
          double& hop = resource_free[2 * rank + 1];
          double begin = std::max(end, hop);
          if (sender) {
            begin = std::max(begin, resource_free[2 * rank + 2]);
            const double* tx = sender + 2 * (phase * (stages - 1) + rank);
            const double busy = tx[0] + tx[1] * (budget - remaining);
            stage = begin + std::min(busy, handoff);
          }
          end = hop = begin + handoff;
        }
      }
      pipeline.push_back({end + host[4 + phase], std::move(sampled)});
      dispatch_ready = now + host[2];
      continue;
    }
    double next = arrived < issued ? arrivals[arrived]
                                   : std::numeric_limits<double>::infinity();
    if (!pipeline.empty()) next = std::min(next, pipeline.front().ready);
    if (eligible && slot) next = std::min(next, dispatch_ready);
    if (!std::isfinite(next) || next <= now) return 2;
    now = next;
  }
  return 0;
}
