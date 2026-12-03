// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Identity G2P behind Kokoro input_type=phonemes: the caller already produced the phonemes, so nothing is rewritten.

#include "misaki/g2p.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace misaki {
namespace {

class PhonemesG2P final : public G2P {
public:
  // The variant is accepted for factory symmetry and unused.
  explicit PhonemesG2P(std::string /*variant*/) {}

  PhonemizeResult phonemize_with_tokens(const std::string &text) const override {
    PhonemizeResult out;
    out.phonemes = text;

    // One token per group of symbols between spaces; every token's phonemes equal its text.
    std::string token;
    auto flush = [&](bool trailing_space) {
      if (token.empty()) {
        return;
      }
      MToken t;
      t.text = token;
      t.phonemes = token;
      t.whitespace = trailing_space ? " " : "";
      out.tokens.push_back(std::move(t));
      token.clear();
    };

    for (char c : text) {
      if (c == ' ') {
        flush(/*trailing_space=*/true);
      } else {
        token.push_back(c);
      }
    }
    flush(/*trailing_space=*/false);

    return out;
  }
};

}  // namespace

std::unique_ptr<G2P> make_phonemes_engine(const std::string &variant) {
  return std::make_unique<PhonemesG2P>(variant);
}

}  // namespace misaki
