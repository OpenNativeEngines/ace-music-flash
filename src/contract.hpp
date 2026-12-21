#pragma once

namespace one::flash::contract {

inline constexpr int frames_per_second = 25;
inline constexpr int max_frames = 768;
inline constexpr int latent_width = 128;
inline constexpr int music_codes = 32768;
inline constexpr int text_codes = 248320;
inline constexpr int max_prompt = 512;
inline constexpr int max_lyrics = 2048;
inline constexpr int max_text_bytes = 4000;
inline constexpr int max_steps = 64;
inline constexpr int sample_rate = 48000;

} // namespace one::flash::contract
