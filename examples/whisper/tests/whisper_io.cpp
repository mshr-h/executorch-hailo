// SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
// SPDX-License-Identifier: MIT

#include "whisper_io.h"

#include <algorithm>
#include <cassert>
#include <sstream>

#include "../../utf8.h"

namespace {
void little(std::ostream& out, unsigned value, int bytes) {
  for (int i = 0; i < bytes; ++i) out.put(char(value >> (8 * i)));
}

void windows(unsigned rate) {
  // Two windows with impulses on either side of the boundary, then a silent
  // window and a partial final window. Read the same stream in one pass too.
  const unsigned size = rate / 100;
  const unsigned frames = 3 * size + 7;
  std::stringstream wav;
  wav << "RIFF";
  little(wav, 36 + frames * 2, 4);
  wav << "WAVEfmt ";
  little(wav, 16, 4);  // PCM format chunk length
  little(wav, 1, 2);   // PCM
  little(wav, 1, 2);   // mono
  little(wav, rate, 4);
  little(wav, rate * 2, 4);
  little(wav, 2, 2);
  little(wav, 16, 2);
  wav << "data";
  little(wav, frames * 2, 4);
  for (unsigned i = 0; i < frames; ++i)
    little(wav, (i == size - 1 || i == size || i == 3 * size) ? 8192 : 0, 2);
  whisper::WavReader reader(wav);
  const auto full = reader.next(640);
  assert(full.size() == (frames * 16000 + rate - 1) / rate);
  assert(reader.next(160).empty());
  whisper::WavReader split(wav);
  for (size_t i = 0; i < 4; ++i) {
    auto part = split.next(160);
    assert(part.size() == std::min<size_t>(160, full.size() - i * 160));
    if (i == 2)
      assert(std::all_of(part.begin(), part.end(),
                         [](double x) { return x == 0; }));
    else
      assert(std::equal(part.begin(), part.end(), full.begin() + i * 160));
  }
  assert(split.next(160).empty());
}
}  // namespace

int main() {
  for (auto rate : {16000, 24000, 48000}) windows(rate);
  using examples::decode_utf8;
  assert(decode_utf8("aあ🌐") == "aあ🌐");
  assert(decode_utf8("a\xe3\x81") == "a");
  assert(decode_utf8("\x80") == "�");
  assert(decode_utf8("\xe3\x81x") == "�x");
  assert(decode_utf8("\xc0\x80") == "��");
  assert(decode_utf8("\xed\xa0\x80") == "���");
  assert(decode_utf8("\xf4\x90\x80\x80") == "����");
}
